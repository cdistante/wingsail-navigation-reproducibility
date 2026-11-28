# Otranto six-degree-of-freedom audit records

These paired records cover the two controlled Otranto retests from 28 November 2026. Each batch used the same 36 routes and settings, with archived wind, surface current and waves, synthetic AIS traffic, delayed and dropped reports, and COLREG-informed guidance. The tactical and actuator predictors used the planar 3-DOF model. The coupled Fossen 6-DOF plant executed the selected controls and supplied the substep trajectory for the applied-step clearance check when contact tracks were available.

## Verify the reported results

Run the verifier from this directory with Python 3.9 or newer. It uses the standard library.

```sh
python3 verify.py
```

The verifier checks the expected case roster, capture phase and order, recorded distance to the waypoint center, paired sailing duration, decision counts, and swept clearance with the reserve. It recomputes the headline counts, extrema and deadline outcome from the bundled records.

| Measure | Six workers | Eight workers |
| --- | ---: | ---: |
| Completed round trips | 36/36 | 36/36 |
| Ordered captures within 50 m | 288/288 | 288/288 |
| Complete underway decisions | 164,112 | 164,112 |
| Decisions at or above 5 s | 0 | 0 |
| Peak complete decision | 2.809 s | 3.058 s |
| Minimum truth-centered full margin after reserve | +27.048 m | +27.048 m |
| Minimum report-centered full margin after reserve | +42.283 m | +42.283 m |
| Both 65 s underway AIS report-age peaks exercised | 35/36 | 35/36 |

Each circuit starts at 001. The capture sequence is outbound 002, 003, 004, 005, then return 004, 003, 002, 001. Each capture uses a 50 m radius. The count includes each repeated waypoint in its own leg phase.

The full margins use the 25 m gap beyond the combined hull radii, the configured AIS uncertainty, and the additional 3 m steering reserve. Independent audits swept the synchronized horizontal segments between 0.05 s integration samples. The truth-centered audit includes all four simulated vessels and uses an audit-only hypothetical 65 s age allowance for the fourth vessel before its first AIS report. The report-centered clearance uses delivered AIS reports.

The complete decision timing starts before observation processing and runs through command acceptance or strict stop within the 5 s simulated control cadence. It excludes post-acceptance plant advancement and routine replay export. Both batches used one numerical-library thread per simulator process, launch spacing of at least two seconds, and deferred audit and video processing. Wall times describe the measured host and workload.

## Files and provenance

- [Paired case records](paired_parallel_deadline.csv) are the archived comparison table. The `before_` columns refer to six workers and `after_` to eight.
- [Capture records](captures.csv) give the phase, waypoint, control step and distance to center measured in both independently audited runs.
- [Case audit excerpts](case_audit.csv) give the model assignments, integration substep and clearance reserve, and the full margins before deducting the reserve. The digest columns identify the original per-case summary, clearance and native decision-interval files underlying these excerpts.
- [Verifier](verify.py) checks agreement between the records and the reported values.

The source extraction cross-checked all 328,224 individual decision intervals against the case maxima and deadline counts. This compact release provides case-level evidence and capture records for result verification. The full trajectories, individual decision intervals, raw forcing and simulation rerun assets are outside this packet. The earlier planar benchmarks and their rerun instructions remain in the repository's results guide.
