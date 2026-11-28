"""Run the existing planar navigation stack against the six-DOF plant."""

from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

from world import navigation_replay
from world.fossen_6dof import Fossen6DOFSaildroneDynamics


@contextmanager
def enable_fossen_6dof(runner):
    """Switch the simulated vessel and the final swept checks together.

    The runner retains its original dynamics in the controller and tactical
    planner. The scoped bindings also support pinned experiment runners whose
    internals must stay identical to the planar comparison runs.
    """
    plant = Fossen6DOFSaildroneDynamics()
    planar_dynamics = runner.Fossen3DOFSaildroneDynamics
    world_step = runner.MaritimeWorld.step
    method_lines = runner.navigation_method_lines
    check_namespace = runner.assess_action.__globals__
    integrate_action = check_namespace["_integrate_action"]

    def replacement(dynamics):
        return plant if isinstance(dynamics, planar_dynamics) else dynamics

    def use_plant(function):
        @wraps(function)
        def simulate(dynamics, *args, **kwargs):
            return function(replacement(dynamics), *args, **kwargs)
        return simulate

    @wraps(world_step)
    def step(world, dynamics, *args, **kwargs):
        return world_step(world, replacement(dynamics), *args, **kwargs)

    @wraps(integrate_action)
    def integrate(dynamics, states, times, observation, action, duration):
        if dynamics is not plant:
            return integrate_action(dynamics, states, times, observation, action, duration)
        trace = plant.step_trace(states[-1], action, observation, duration)
        start = times[-1]
        states.extend(trace)
        times.extend(start + duration * index / len(trace) for index in range(1, len(trace) + 1))

    @wraps(method_lines)
    def describe(arguments):
        return (
            *(line.replace("Fossen 3-DOF", "Fossen 6-DOF plant") for line in method_lines(arguments)),
            "3-DOF tactical and actuator prediction · 6-DOF applied-action sweep",
        )

    with ExitStack() as scope:
        scope.enter_context(patch.object(runner.MaritimeWorld, "step", step))
        scope.enter_context(patch.object(runner, "navigation_method_lines", describe))
        scope.enter_context(patch.object(navigation_replay, "VERSION", 2))
        scope.enter_context(patch.dict(check_namespace, {"_integrate_action": integrate}))
        for name in ("assess_action", "chart_action_is_clear", "fallback_action"):
            scope.enter_context(patch.object(runner, name, use_plant(getattr(runner, name))))
        yield plant
