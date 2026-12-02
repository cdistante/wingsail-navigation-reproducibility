# I-Boat architecture reviewer guide

This guide accompanies *Closed-Loop Navigation of an Autonomous Wingsail
Vessel with Forecast Tacking and Time-Aware AIS*. The architecture evaluates
Harmonic Gamma and anisotropic diffusion with Direct acados NMPC, planar
Fossen prediction, and a coupled Fossen execution plant and safety screen.
The article distinguishes fixed-clock traffic from adaptive encounters and
reports clearance relative to both simulated traffic and received tracks.

## Verify from a clean public checkout

The verification uses Git, Python 3 and a SHA-256 command. Clone the
`paper-v1.3` release branch over HTTPS, then run the checks from the repository root.

```sh
git clone --branch paper-v1.3 --single-branch \
  https://github.com/cdistante/wingsail-navigation-reproducibility.git
cd wingsail-navigation-reproducibility
git rev-parse HEAD
shasum -a 256 -c SHA256SUMS
python3 scripts/verify_iboat_architecture.py
```

On Linux, `sha256sum -c SHA256SUMS` is equivalent. Verification uses the
released audit records and requires no GitHub login, solver, GPU, weather
download or access to the authors' machine. The checks compare the recorded
captures and timing and clearance measurements with the article's tables.
They verify the archived results. Running the simulations and rebuilding
the underlying swept-clearance audits are separate tasks.

## Architecture figure

[English figure](figures/iboat_navigation_architecture_en.png)

Harmonic Gamma and anisotropic diffusion are alternative local planners.
The figure uses 3-DOF prediction inside acados and 6-DOF for execution and
safety checks. The map is illustrative. The generated vessel illustration
is based on the published I-Boat design (Figure 1, CC BY 4.0).
[Mankina et al., I-Boat](https://ceur-ws.org/Vol-4121/Ital-IA_2025_paper_85.pdf#page=2)

## Evidence and reported outcomes

The [audit directory](../data/architecture_audits/) contains case records
and provenance. Each group links compact result entries to its source audit
files. Captures are ordered, and capped runs contribute captures without
contributing a finish time.

| Audit group | Article result |
| --- | --- |
| [Saved routes](../data/architecture_audits/saved_routes/) | Gamma and anisotropic diffusion each finish 4/7 short routes and capture 11/16 short-route marks. All four shared finish times tie. Naples and Corfu each have a three-hour progress window. |
| [Fixed-clock traffic](../data/architecture_audits/fixed_traffic/) | Four Gamma and two diffusion runs finish, with 48 captures at 50 m. The 27,045 complete decisions stay below 5 s. The minimum full truth-centered margin is +86.732 m and the peak decision is 2.157 s. |
| [Adaptive lookout](../data/architecture_audits/adaptive_lookout/) | All four configurations capture 8/8 marks. The selected degraded-lookout case with planar prediction finishes in 2:18:55 with +4.932 m truth-centered margin. The coupled-predictor case finishes in 3:43:15 with a −1.127 m margin and a positive fused-track margin. |
| [Fixed predictor](../data/architecture_audits/fixed_predictor/) | With common fixed traffic, planar and coupled NMPC predictors finish in 1:59:50 and 3:40:10. Their full truth-centered minima are +98.985 m and +87.600 m. Both use the later internal 6-DOF first-action veto. |
| [Transfer controls](../data/architecture_audits/transfer/) | The four classical controls capture 5/20 marks and complete 1/4 routes. Across 9,047 decisions, the maximum is 1.212 s, with a minimum full truth-centered margin of +17.680 m. |

The six earlier fixed-clock runs are selected by their classical control
recipes from the larger parallel campaign. They document the 6-DOF
applied-action sweep. The later predictor tests also document the internal
first-action veto in acados. For the adaptive lookout runs, a change in the
boat trajectory also changes encounter placement. The two predictor
comparisons therefore answer different questions.

Full AIS margins include hull radii, the nominal 25 m gap, uncertainty
from aged AIS or lookout observations, and a 3 m steering reserve. A
truth-centered margin uses simulated contact positions. A received or
fused margin uses the estimates available to the controller. A negative
signed margin denotes entry into the specified envelope. Decision timing
uses the recorded host and scope of each audit.

## Historical simulator and audits

Use the [earlier result guide](RESULTS.md) and
[simulator setup](RUN_SIMULATION.md#historical-planar-reruns) for the
historical release and its runnable benchmarks. The source receipts in
the new audit groups identify the newer V2 cases. The public verification
command above operates directly on the published architecture audits.
