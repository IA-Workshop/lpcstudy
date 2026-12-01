# RQ5-12: design-seed stores and training-pool label report

Development seeds DEV-1 to DEV-4 only. Driver `tools/rq5_driver.py`, preset `phasej`, PLP intervention G2 (AM-42, "G2, not validated"), manifest `rq5.sweep.build_manifest(seed)`. DEV-1 was rerun with the G2 driver, so all four seeds share one driver version. Commit at run time: b497409.

## Stores

| Seed | Store | Cells | Exit | Tracebacks |
|---|---|---|---|---|
| DEV-1 | `runs/dev/rq5/DEV-1` | 42 (lorenz63, rossler, chua, rossler_hyper; 11 each, 9 for hyper) | 0 | 0 |
| DEV-2 | `runs/dev/rq5/DEV-2` | 42 | 0 | 0 |
| DEV-3 | `runs/dev/rq5/DEV-3` | 42 | 0 | 0 |
| DEV-4 | `runs/dev/rq5/DEV-4` | 42 | 0 | 0 |

Logs: `runs/dev/rq5/driver-DEV-n.log`; manifests `runs/dev/rq5/manifest-DEV-n.json`. No crash, no driver fix, no code change. Wall clock about 12.5 h per seed (two slots in parallel: DEV-2 and DEV-3, then DEV-4 and DEV-1). The rossler_hyper cells dominate (context build about 1 h, then 0.8 to 1.2 h per cell), so the plan's 4 h per run was low by a factor of about 3.

## Training-pool label report (T5b cell rho0.01_n10000, theta 0.2, G2)

Label = stable failed origins (AM-4). Counts are distinct (seed, state) pairs per class (AM-27); minimum 50 per class (`MIN_STATES`). The pool is DEV-1 to DEV-4.

| System | Failed | Excluded (borderline + unstable) | Excluded share | 40 % flag |
|---|---|---|---|---|
| lorenz63 | 8788 | 899 | 10.2 % | no |
| rossler | 72 | 4 | 5.6 % | no |
| chua | 5206 | 545 | 10.5 % | no |

Distinct states per class in the pool (origins in brackets):

| System | A | B | C | D | Categories kept (>= 50) | Estimable |
|---|---|---|---|---|---|---|
| lorenz63 | 2452 (4971) | 316 (566) | 75 (123) | 1377 (2229) | A, B, C, D | yes |
| rossler | 23 (23) | 0 (0) | 0 (0) | 42 (45) | none | no |
| chua | 1329 (1925) | 28 (43) | 10 (13) | 1844 (2680) | A, D | yes (2 categories) |

Per seed (distinct states A / B / C / D; failed, stable):

| System | DEV-1 | DEV-2 | DEV-3 | DEV-4 |
|---|---|---|---|---|
| lorenz63 | 545/64/20/382; 2027, 1820 | 552/86/22/330; 2017, 1796 | 732/80/16/348; 2492, 2307 | 623/86/17/317; 2252, 1966 |
| rossler | 4/0/0/16; 21, 21 | 8/0/0/9; 20, 18 | 5/0/0/8; 14, 13 | 6/0/0/9; 17, 16 |
| chua | 341/6/4/415; 1195, 1097 | 391/9/2/438; 1357, 1237 | 347/8/3/505; 1418, 1251 | 250/5/1/486; 1236, 1076 |

Full per-seed JSON (status counts, origins): `docs/agent/notes/rq5/rq5-12-label-report.json`, produced by `tools/rq5_label_report.py`.

## Findings that need the owner's eye

1. **Rossler is not estimable.** Only 72 failed origins in the whole pool (14 to 21 per seed of 16000), so no class reaches 50 distinct states (D has 42, A has 23). Under AM-42 the system leaves T5b; with chua and lorenz63 it leaves two systems, which is the `MIN_SYSTEMS = 2` floor of the family average. Not merged, not relaxed.
2. **Chua keeps two categories only.** B (28) and C (10) are below 50 and are dropped, not merged (AM-42).
3. **No 40 % flag.** The excluded shares are 5.6 to 10.5 %.
4. G2 is not a validated PLP intervention (AM-42); every table above carries that label.

## Power statement (AM-27)

The minimum is 50 distinct states per class; origins are also reported. SD(delta F1_avg) is about 0.035 for two systems at the minimum, so the lower confidence bound is positive only if delta F1_avg is at least about 0.06. This applies to the two estimable systems here (lorenz63 with four categories, chua with two). Both exceed the minimum in every kept class, lorenz63 by a wide margin (smallest kept class: C with 75 states), so lorenz63 is not power-limited, and chua's A and D classes are large; the binding limit is the family average over two systems.
