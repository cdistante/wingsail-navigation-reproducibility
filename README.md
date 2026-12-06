# Autonomous wingsail navigation reproducibility

## I-Boat architecture edition

The `paper-v1.4.1` release provides the [current reviewer guide](docs/IBOAT_REVIEWER_EVIDENCE.md),
the [reviewer evidence archive](https://github.com/cdistante/wingsail-navigation-reproducibility/releases/download/paper-v1.4.1/reviewer_evidence.zip) and the
[Taranto recentered-chart comparison](docs/IBOAT_REVIEWER_EVIDENCE.md#taranto-recentered-chart-comparison).
Public HTTPS checkout and offline verification require no login.

### Historical I-Boat audits (`paper-v1.3`)

Start with the [reviewer verification guide](docs/IBOAT_ARCHITECTURE.md) for
the architecture-focused article. It provides the
[English architecture figure](docs/figures/iboat_navigation_architecture_en.png),
[classical experiment audits](data/architecture_audits/) and a Python
verifier. The `paper-v1.3` release branch contains the figure, evidence and guide. Public
HTTPS checkout and verification require no GitHub account.

## Earlier studies and releases

Research materials for *Forecast and Learned Guidance for an Autonomous Wingsail Vessel in Six-DOF Simulation with Delayed AIS*. The study evaluates closed-loop waypoint execution under archived wind, current and waves, with synthetic traffic and controlled AIS report delays and dropouts.

### Earlier verification and simulator guides

- [Clone the public repository and verify the reported results](docs/RESULTS.md#verify-from-a-fresh-checkout) from the pinned six-DOF results commit.
- [Inspect the six-DOF Otranto audit](data/reviewer_reruns/otranto_6dof/) and [Brindisi plant comparisons](data/reviewer_reruns/brindisi_6dof/) with recorded waypoint, clearance and timing results.
- [Inspect the historical planar Otranto and Brindisi reruns](data/reviewer_reruns/README.md) with per-case audits, replays and telemetry.
- [Run the simulator](docs/RUN_SIMULATION.md) for setup, a small test, and the commands and prerequisites for the native Brindisi and Otranto workflows.
- [Check data provenance and access](docs/DATA.md) for the archived forcing, bathymetry, and AIS fixtures.

The checks use the archived records and Python's standard library. To
run the [historical planar simulations](docs/RUN_SIMULATION.md#historical-planar-reruns),
use a separate `paper-v1.2` checkout with the source versions pinned
in the original run receipts.

## What's in the repository

| Path | Contents |
|---|---|
| `world/` | Vessel dynamics, guidance, tack scheduling, NMPC integration and AIS screening |
| `current_route/` | GPX waypoints for the study routes |
| `data/results/` | Selected experiment records, inputs, reference outputs and reproduction scripts organized by study |
| `tests/` | Simulator regression tests |

The primary Otranto evaluation uses planar tactical and actuator prediction with a coupled Fossen execution plant. The two controlled batches each completed all 36 round trips and recorded 288 ordered captures at 50 m. Each batch recorded 164,112 underway control decisions below 5 s. The six- and eight-worker maxima were 2.809 s and 3.058 s. The [cross-check guide](docs/RESULTS.md#six-dof-evaluation) explains the two clearance measures and the scope of the published records. Runtime measurements reflect the original hardware, solver and workload.

Follow the attribution and source terms in [the data guide](docs/DATA.md) when reusing the environmental inputs.
