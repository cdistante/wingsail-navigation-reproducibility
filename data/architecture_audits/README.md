# I-Boat architecture audits

These records support the architecture-focused manuscript. Start with the
[reviewer guide](../../docs/IBOAT_ARCHITECTURE.md) for a public checkout and
the verification commands. All traffic in the included trials is simulated.

| Group | Runs | Scope |
| --- | ---: | --- |
| [Saved routes](saved_routes/) | 18 | Nine routes, matched Gamma and anisotropic diffusion with Direct acados and a planar predictor |
| [Fixed-clock traffic](fixed_traffic/) | 6 | Four classical Gamma and two classical anisotropic diffusion runs with time-aware AIS |
| [Adaptive lookout](adaptive_lookout/) | 4 | Four Otranto configurations with adaptive traffic and modeled lookout |
| [Fixed predictor](fixed_predictor/) | 2 | Planar versus coupled acados prediction under matched fixed traffic |
| [Transfer controls](transfer/) | 4 | Classical controls on held-out Otranto and Brindisi cases |

The `runs.json` files provide a common case index. The adjacent records
preserve the audited captures, margins, timing and provenance available for
each cohort. The manifests bind the published files. Archived source hashes
identify original records where publication required portable paths or
an extraction of the classical cases.
