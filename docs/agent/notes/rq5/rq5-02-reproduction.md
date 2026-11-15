# RQ5-02 reproduction, DEV-1 phasej (AM-6, AM-6b)

DEVELOPMENT (DEV-1): not a hypothesis test. GPU run unchanged; verdict recomputed offline from `reproduction.json` (`data/reproduction_am6b.json`).

Cause of cp_pass=False: `main_digest` compared against the `full` reference (n_test 1000 vs 4000, digest of a different-length trajectory). No leaf differed, and the moment cells never entered the old criterion.

| Leaf | Tier | Result (3 systems) |
|---|---|---|
| main_digest vs phasej | CP bitwise | equal |
| main_digest vs full | not comparable (AM-6b) | skipped; prefix leaves carry it |
| cp_err_full, eps_s, oracle_state | CP bitwise | 0 differing, both references |
| plp_err_full, E_P, E_C, C, a5_leaf, a5_mse_href, w_star_href (per origin) | bitwise | 0 differing (4000 and 1000 states) |
| T3 | PLP | t3_pass true (tier bitwise) |
| E_C, E_P, C groups 1 vs reference | AM-6b bound 4.4e-14 | within (max 0.09 of bound) |
| E_C, E_P groups 8 vs 1 | AM-6b bound | within (max 0.016 of bound) |
| C groups 8 vs 1 | AM-6b bound | rossler, chua within; lorenz63 inconclusive offline |

Lorenz63 C groups 8 vs 1: only the maximum relative difference (3.3e-13, at a state with small |C|) was stored, so the per-state check cannot be formed; the aggregate form gives 4.4 times the bound and is not a finding of failure. The live check now stores per-state ratios. Verdict: passed=false, not established; one moment-only rerun with the per-state check settles it.
