# Matched 3-DOF and 6-DOF Brindisi replays

These records compare both execution plants under full archived wind,
surface current and waves on the October and November Brindisi rosters.
The six-DOF arms retain the planar preview and native trim-feedback
helm. The immediate helm sweep and applied action use the coupled
plant. Traffic is synthetic, with delayed and dropped AIS reports.

- [Matched cases](matched_cases.csv) give per-case outcomes for each plant.
- [Matched arms](matched_arms.csv) give per-arm counts, paired times,
  full AIS margins after the 3 m reserve, and timing statistics.

For the protected-departure persistence arm, the October 6-DOF batch
completed 6/12 cases with 20/28 captures. The November batch completed
12/12 with 28/28 captures. In both, the smallest truth-centered full
margin was +14.746 m over cases with applied motion. In October two
cases waited in protected staging without launching.

From the repository root:

~~~sh
python3 data/reviewer_reruns/brindisi_6dof/verify.py
~~~

The verifier re-aggregates the protected-departure headline comparison
from the archived case records. A full rerun requires the original
experiment inputs and runtime.
