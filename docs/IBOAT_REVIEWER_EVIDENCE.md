# Verify the current I-Boat manuscript results

`paper-v1.4.1` provides the evidence for the architecture-focused manuscript
*Closed-Loop Navigation of an Autonomous Wingsail Vessel with Forecast Tacking
and Time-Aware AIS*. Download the [reviewer evidence archive](https://github.com/cdistante/wingsail-navigation-reproducibility/releases/download/paper-v1.4/reviewer_evidence.zip)
and [SHA-256 checksums](../releases/paper-v1.4.1/SHA256SUMS), or use the checkout below.

## Verify from a clean checkout

```sh
git clone --depth 1 --branch reviewer-evidence-v1.4.1 --single-branch \
  https://github.com/cdistante/wingsail-navigation-reproducibility.git
cd wingsail-navigation-reproducibility/releases/paper-v1.4.1
release=https://github.com/cdistante/wingsail-navigation-reproducibility/releases/download/paper-v1.4
curl --fail --location --remote-name "$release/reviewer_evidence.zip"
shasum -a 256 -c SHA256SUMS
python3 -m zipfile -e reviewer_evidence.zip .
cd reviewer_evidence
python3 verify.py
```

The corrected checkout contains the byte-exact Taranto CSVs. The ZIP is the
original public asset from `paper-v1.4`, bound by the checksums in this checkout.
The checkout and archive are public. Use Python 3.9 or later and its standard
library. On systems with `sha256sum`, use `sha256sum -c SHA256SUMS` for the
outer integrity check. `python3 verify.py --json` emits a machine-readable
report. The extracted `TABLE_MAP.md` maps each manuscript table to the
recorded evidence. The verifier checks the archive hashes and recomputes
selected numerical findings from the published records, without a simulator
installation or network access.

## Taranto recentered-chart comparison

The [paired results](../releases/paper-v1.4.1/taranto/paired_recentered_chart.csv),
[ordered captures](../releases/paper-v1.4.1/taranto/waypoints.csv) and
[applied acados references by leg](../releases/paper-v1.4.1/taranto/acados_reference_legs.csv)
are available directly in the repository. The
[endpoint audit](../releases/paper-v1.4.1/taranto/independent_recentered_chart.csv)
and [reference audit](../releases/paper-v1.4.1/taranto/acados_reference_audit.json)
record the numerical checks for this matched simulation. Both runs use a 50 m
capture radius, a 45° bow reference no-go rule, the same archived wind,
current and waves, and the same synthetic AIS and lookout inputs.

| Guidance | Captures in order | Sailing time | Minimum full truth-centered AIS margin | Peak control cycle |
| --- | ---: | ---: | ---: | ---: |
| Gamma | 12/12 | 7:48:10 | +13.187 m | 1.650 s |
| Diffusion | 12/12 | 7:54:35 | +13.187 m | 1.645 s |

The two runs certify 11,313 applied endpoints on the newly centered chart.
The minimum endpoint margin is 57.500 m. The swept audit on the current
chart reports a separate minimum of 56.423 m.

The evidence archive includes both V5 native replays, their corresponding
V4 replays, receiver ledgers and the V5 acados logs under
`reviewer_evidence/evidence/taranto_recentered/` and
`reviewer_evidence/evidence/taranto_adaptive/matched/`. The public logs replace
private workstation paths in diagnostic lines. The archive documents the
original and published fingerprints and verifies the retained numerical lines.

The [historical v1.3 guide](IBOAT_ARCHITECTURE.md) covers the earlier 34 runs.
Regenerating trajectories and clearance from raw inputs uses the matching
V2 source, simulator dependencies and archived forcing and traffic fixtures
listed in the Supplement and in the evidence archive's `README.md`.
