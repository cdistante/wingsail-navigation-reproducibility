# Autonomous wingsail navigation reproducibility

Research materials for *Forecast and Learned Guidance for an Autonomous Wingsail Vessel in Six-DOF Simulation with Delayed AIS*. The study evaluates closed-loop waypoint execution under archived wind, current and waves, with synthetic traffic and controlled AIS report delays and dropouts.

## Start here

- [Verify the reported results](docs/RESULTS.md) using the recorded outcomes and paired comparisons.
- [Inspect the six-DOF Otranto audit](data/reviewer_reruns/otranto_6dof/) and [Brindisi plant comparisons](data/reviewer_reruns/brindisi_6dof/) with recorded waypoint, clearance and timing results.
- [Inspect the historical planar Otranto and Brindisi reruns](data/reviewer_reruns/README.md) with per-case audits, replays and telemetry.
- [Run the simulator](docs/RUN_SIMULATION.md) for setup, a small test, and the commands and prerequisites for the native Brindisi and Otranto workflows.
- [Check data provenance and access](docs/DATA.md) for the archived forcing, bathymetry, and AIS fixtures.

The `paper-v1.1` tag pins the historical planar simulator setup. The `paper-v1.2` tag includes its fresh rerun evidence. On the current branch, verify the released files and recompute the reported comparisons from the archived records:

```sh
shasum -a 256 -c SHA256SUMS
python3 scripts/verify_reported_results.py
python3 data/reviewer_reruns/otranto_6dof/verify.py
python3 data/reviewer_reruns/brindisi_6dof/verify.py
```

## What's in the repository

| Path | Contents |
|---|---|
| `world/` | Vessel dynamics, guidance, tack scheduling, NMPC integration and AIS screening |
| `current_route/` | GPX waypoints for the study routes |
| `data/results/` | Selected experiment records, inputs, reference outputs and reproduction scripts organized by study |
| `tests/` | Simulator regression tests |

The primary Otranto evaluation uses planar tactical and actuator prediction with a coupled Fossen execution plant. The two controlled batches each completed all 36 round trips and recorded 288 ordered captures at 50 m. Each batch recorded 164,112 underway control decisions below 5 s. The six- and eight-worker maxima were 2.809 s and 3.058 s. The [cross-check guide](docs/RESULTS.md#six-dof-evaluation) explains the two clearance measures and the scope of the published records. Runtime measurements reflect the original hardware, solver and workload.

Follow the attribution and source terms in [the data guide](docs/DATA.md) when reusing the environmental inputs.
