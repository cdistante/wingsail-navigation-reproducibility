"""Regressions for the six-DOF plant and its applied-action integration."""

from dataclasses import replace
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from world import BoatAction, BoatState, Current, LocalGrid, SaildroneMPC, Wave, Wind, WorldObservation
from world import run_legacy_fossen as runner
from world._geo import local_east_north_metres
from world.ais_avoidance import AISPrediction
from world.animate_episode import EpisodeFrame
from world.fossen_6dof import BoatState6DOF, Fossen6DOFSaildroneDynamics
from world.fossen_6dof_integration import enable_fossen_6dof
from world.navigation_replay import NavigationRecorder, load_navigation_replay


class Fossen6DOFTests(unittest.TestCase):
    def setUp(self):
        self.plant = Fossen6DOFSaildroneDynamics()
        self.state = BoatState(40.15, 18.49, 20.0, 0.0)
        self.observation = WorldObservation(np.datetime64("2026-11-25T20:00:00"), self.state,
                                            Wind(0.0, 0.0, 0.0, 0.0), None, None, None, None, None, ())

    def test_calm_equilibrium_and_displaced_free_decay(self):
        action = BoatAction(0.0, 0.0)
        equilibrium = self.plant.step(self.state, action, self.observation, 5.0)
        self.assertIsInstance(equilibrium, BoatState6DOF)
        self.assertEqual((equilibrium.latitude, equilibrium.longitude, equilibrium.heading, equilibrium.speed),
                         (self.state.latitude, self.state.longitude, self.state.heading, 0.0))
        self.assertTrue(np.all(np.linalg.eigvalsh(self.plant.parameters.mass_matrix) > 0.0))
        state = replace(equilibrium, heave_m=0.1, heel=10.0, pitch=4.0)
        settled = self.plant.step(state, action, self.observation, 25.0)
        np.testing.assert_allclose((settled.heave_m, settled.heel, settled.pitch), 0.0, atol=0.01)

    def test_current_translation_and_wave_excitation(self):
        action = BoatAction(0.0, 0.0)
        drift = replace(self.observation, wind=Wind(0.4, 0.0, 0.4, 270.0),
                        current=Current(0.4, 0.0, 0.4, 90.0, 0.0))
        state = self.plant.step(self.state, action, drift, 5.0)
        east, north = local_east_north_metres(state.latitude, state.longitude,
                                              self.state.latitude, self.state.longitude)
        self.assertAlmostEqual(east, 2.0, places=5)
        self.assertAlmostEqual(north, 0.0, places=8)
        wave = replace(drift, wave=Wave(1.2, 75.0, 5.0))
        trace = self.plant.step_trace(self.state, action, wave, 5.0)
        self.assertEqual(len(trace), 100)
        self.assertEqual(trace[-1], self.plant.step(self.state, action, wave, 5.0))
        self.assertGreater(max(abs(state.heave_m) for state in trace), 0.1)
        self.assertGreater(max(abs(state.pitch) for state in trace), 0.05)
        self.assertGreater(max(abs(state.heel) for state in trace), 0.05)

    def test_screen_and_world_advance_share_six_dof_trajectory(self):
        class CaptureSweep:
            def assess_rollout(self, states, times, **kwargs):
                return states, times

        planar = runner.Fossen3DOFSaildroneDynamics()
        action = BoatAction(12.0, -15.0)
        observation = replace(self.observation, wind=Wind(3.0, -4.0, 5.0, 323.13), wave=Wave(1.1, 27.0, 6.0))
        original = runner.assess_action
        world = runner.MaritimeWorld()
        with enable_fossen_6dof(runner) as plant:
            chart, (substates, times) = runner.assess_action(planar, self.state, observation, action,
                                                             5.0, None, None, CaptureSweep())
            with patch.object(world, "observe", side_effect=lambda boat, when, **kwargs:
                              replace(observation, boat=boat, time=when)):
                transition = world.step(planar, self.state, action, observation.time, 5.0)
            self.assertTrue(chart)
            self.assertEqual(tuple(substates[1:]), plant.step_trace(self.state, action, observation, 5.0))
            self.assertEqual(transition.next_observation.boat, substates[-1])
            self.assertEqual(times[0], 0.0)
            self.assertEqual(times[-1], 5.0)
        self.assertIs(runner.assess_action, original)

    def test_replay_round_trip_keeps_vertical_and_angular_state(self):
        state = self.plant.step(self.state, BoatAction(1.0, -10.0),
                                replace(self.observation, wave=Wave(1.2, 75.0, 5.0)), 5.0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "navigation.jsonl.gz"
            with enable_fossen_6dof(runner), NavigationRecorder(path) as recorder:
                recorder.record(EpisodeFrame(self.state, self.observation))
                recorder.record(EpisodeFrame(state, replace(self.observation, boat=state)))
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                self.assertEqual(json.loads(next(stream))["version"], 2)
            frames = load_navigation_replay(path).frames
            self.assertEqual(frames[0].state, self.state)
            self.assertEqual(frames[1].state, state)
            self.assertEqual(frames[1].observation.boat, state)

    def test_ais_fallback_can_screen_a_six_dof_action_and_coast(self):
        planar = runner.Fossen3DOFSaildroneDynamics()
        grid = LocalGrid(np.zeros((1, 21, 21)), ("chart",), 20.0, 420.0,
                         self.state.latitude, self.state.longitude)
        clear = np.zeros((21, 21), dtype=bool)
        with enable_fossen_6dof(runner):
            selected = runner.fallback_action(planar, SaildroneMPC(), self.state, self.observation, grid, clear,
                                              AISPrediction.from_observation(self.observation), 5.0,
                                              full_clearance_only=True)
        self.assertEqual(selected.mode, "depower")
        self.assertTrue(selected.assessment.safe)


if __name__ == "__main__":
    unittest.main()
