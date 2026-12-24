# Index of the original files

<!-- techlint: ste flavored -->
<!-- techlint: glossary glossary.md -->

This index lists the original files by topic, so that you can find the source of a statement. The files are unchanged records: many are drafts, and later files can correct earlier ones. Read a guide first, for example [technical-lessons.md](technical-lessons.md). Terms and identifiers are in the [Glossary of terms](glossary.md#glossary-of-terms) and the [Glossary of symbols](glossary.md#glossary-of-symbols).

Each note is in `notes/`. If a folder has the same name, or the same name with `-scripts`, it holds the programs and logs of that note. The *unit files* in `records/work/` are the work records, one for each task.

## The design and the rules before the freeze

| File | Content |
|---|---|
| [2026-10-10-v3-concordance.md](notes/2026-10-10-v3-concordance.md) | Comparison of design version 3 with version 2 and the code, row by row |
| [2026-10-10-rulings-for-owner.md](notes/2026-10-10-rulings-for-owner.md) | The first questions to the owner, each with a recommendation |
| [2026-10-10-math-view-referral-rulings.md](notes/2026-10-10-math-view-referral-rulings.md) | The mathematical view of those questions |
| [2026-10-11-amendments-for-owner.md](notes/2026-10-11-amendments-for-owner.md) | Running list of text changes and owner answers until the freeze |
| [2026-10-18-def0005-document-edits.md](notes/2026-10-18-def0005-document-edits.md), [2026-10-18-doc-edits-applied.md](notes/2026-10-18-doc-edits-applied.md) | Exact edits of the design documents, and the patches |
| [2026-10-18-owner-decision-drafts.md](notes/2026-10-18-owner-decision-drafts.md) | Drafts of the reproducibility and sample-size decisions |
| [2026-10-18-freeze-blockers.md](notes/2026-10-18-freeze-blockers.md), [2026-10-18-freeze-checklist.md](notes/2026-10-18-freeze-checklist.md) | What had to be done before the freeze, with the evidence |
| [2026-10-18-owner-review-packet.md](notes/2026-10-18-owner-review-packet.md) | Reading list for the owner's review |
| [2026-10-18-ledger-batch-draft.md](notes/2026-10-18-ledger-batch-draft.md) | Draft ledger entries |
| [2026-10-18-nvvuq-status-lines-proposal.md](notes/2026-10-18-nvvuq-status-lines-proposal.md) | State of each numerical-quality rule |
| [2026-10-18-plan-amendments-12-13-draft.md](notes/2026-10-18-plan-amendments-12-13-draft.md) | Two late changes of the rehearsal plan |
| [2026-10-18-requirements-lock-proposed.txt](notes/2026-10-18-requirements-lock-proposed.txt) | Proposed list of exact package versions |
| [2026-10-18-def0001-v4-verification.md](notes/2026-10-18-def0001-v4-verification.md) | Second search for places where the code replaces values |

## Mathematics and theorems

| File | Content |
|---|---|
| [theorem_checks/theorem_proofs_detailed.md](notes/theorem_checks/theorem_proofs_detailed.md) | Detailed proofs of the theorems, with check programs |
| [2026-10-19-math-other-attractors.md](notes/2026-10-19-math-other-attractors.md) | Are the theorems correct, and which other systems test them? |
| [2026-10-21-math-theory-verification.md](notes/2026-10-21-math-theory-verification.md) | Independent check of each proof |
| [2026-10-21-theory-dump-checks.md](notes/2026-10-21-theory-dump-checks.md) | The theorems compared with stored development data |
| [2026-10-21-draft-theorem-program-amendments.md](notes/2026-10-21-draft-theorem-program-amendments.md), [2026-10-21-draft-gain-screen-decision.md](notes/2026-10-21-draft-gain-screen-decision.md) | Proposed corrections of the theorem text and of the test of the gain bound |
| [2026-10-25-a4-coefficient-ablation-stage1.md](notes/2026-10-25-a4-coefficient-ablation-stage1.md) | Which coefficients of rule A4 matter |

## Numerical methods and checks

| File | Content |
|---|---|
| [2026-10-10-research-lyapunov.md](notes/2026-10-10-research-lyapunov.md) | Published Lyapunov exponents |
| [2026-10-10-research-levina-bickel.md](notes/2026-10-10-research-levina-bickel.md) | Source of the dimension estimate |
| [2026-10-11-research-ami-delay.md](notes/2026-10-11-research-ami-delay.md) | Published delay for Lorenz-63 |
| [2026-10-11-research-xla-threads.md](notes/2026-10-11-research-xla-threads.md) | How to limit CPU threads in JAX |
| [2026-10-13-v6-margin-mathematics.md](notes/2026-10-13-v6-margin-mathematics.md) | Why check V6 sometimes fails, and how often |
| [2026-10-17-v6-v4-offline-check.md](notes/2026-10-17-v6-v4-offline-check.md) | The same question on four development seeds |
| [2026-10-25-v7-diagnosis.md](notes/2026-10-25-v7-diagnosis.md) | Why the state estimator fails on S2 to S6 |
| [2026-10-27-chua-v1-diagnosis.md](notes/2026-10-27-chua-v1-diagnosis.md) | Why check V1 fails on some Chua seeds |
| [2026-10-14-math-wu0005-6-rule-r-reading.md](notes/2026-10-14-math-wu0005-6-rule-r-reading.md) | How to read the rule of the iteration study |

## Statistics and the rehearsal

| File | Content |
|---|---|
| [2026-10-11-math-wu0002-6.md](notes/2026-10-11-math-wu0002-6.md) | Statistics of hypothesis H2a and of the estimate Q-N |
| [2026-10-11-math-wu0006.md](notes/2026-10-11-math-wu0006.md) | How often the intervals contain the true value |
| [2026-10-14-math-wu0003.md](notes/2026-10-14-math-wu0003.md) | Rules for comparing two runs, and projection to the full size |
| [2026-10-14-math-wu0003-3a-kappa.md](notes/2026-10-14-math-wu0003-3a-kappa.md) | Effect of the number of noise draws on the interval width |
| [2026-10-14-math-wu0003-9-q1.md](notes/2026-10-14-math-wu0003-9-q1.md) | Tolerances of the fitted quantities |
| [2026-10-14-math-wu0003-ma1.md](notes/2026-10-14-math-wu0003-ma1.md) | How much each state contributes to the statistic of H1a |
| [2026-10-17-h1d-spearman-mismatch.md](notes/2026-10-17-h1d-spearman-mismatch.md) | Why a stored copy gave another rank correlation |
| [2026-10-17-math-block-length.md](notes/2026-10-17-math-block-length.md) | Choice of the block length for the bootstrap |
| [2026-10-18-dev-rehearsal-report-draft.md](notes/2026-10-18-dev-rehearsal-report-draft.md) | Draft report of the rehearsal |
| [2026-10-19-future-bayesian-analysis.md](notes/2026-10-19-future-bayesian-analysis.md) | Idea for a later Bayesian analysis |
| [2026-10-21-def0022-proposal.md](notes/2026-10-21-def0022-proposal.md) | The low power of one part of H2a |

## The CONF-1 result: findings, audits and promotion

| File | Content |
|---|---|
| [2026-10-19-preliminary-findings-plan.md](notes/2026-10-19-preliminary-findings-plan.md) | Plan of the findings document |
| [2026-10-20-prelim-findings-conf1.md](notes/2026-10-20-prelim-findings-conf1.md) | The findings before promotion, with a trace of each number. The official text is `promoted/CONF-1/report.md` |
| [2026-10-19-prelim-findings-dryrun-dev2.md](notes/2026-10-19-prelim-findings-dryrun-dev2.md) | Practice version on the development seed DEV-2 |
| [2026-10-21-audit-pre-promotion-conf1.md](notes/2026-10-21-audit-pre-promotion-conf1.md), [2026-10-22-audit-promotion-conf1.md](notes/2026-10-22-audit-promotion-conf1.md) | The two audits |
| [2026-10-21-b1-minors-report.md](notes/2026-10-21-b1-minors-report.md), [2026-10-21-b1-minors-review.md](notes/2026-10-21-b1-minors-review.md) | Corrections after the first audit |
| [2026-10-21-promotion-figure-map.md](notes/2026-10-21-promotion-figure-map.md) | Which figure shows which experiment |
| [2026-10-22-promotion-proposal.md](notes/2026-10-22-promotion-proposal.md), [2026-10-23-promotion-closeout.md](notes/2026-10-23-promotion-closeout.md) | Proposal and final record of the promotion |

## More systems and the Dysts collection (phase H)

| File | Content |
|---|---|
| [2026-10-20-extension-schedule.md](notes/2026-10-20-extension-schedule.md) | Schedule of the extension |
| [2026-10-20-math-extension-specs.md](notes/2026-10-20-math-extension-specs.md), [2026-10-20-math-extension-specs-2.md](notes/2026-10-20-math-extension-specs-2.md) | Equations and settings of S1 to S6 |
| [2026-10-25-extension-parameter-check.md](notes/2026-10-25-extension-parameter-check.md) | The equations compared with their sources |
| [2026-10-23-extension-ensemble-summary.md](notes/2026-10-23-extension-ensemble-summary.md) | Development results of S1 to S6 |
| [2026-10-19-researcher-attractor-references.md](notes/2026-10-19-researcher-attractor-references.md) | Literature on possible systems |
| [2026-10-20-researcher-dysts-extension.md](notes/2026-10-20-researcher-dysts-extension.md), [2026-10-20-researcher-dysts-equations.md](notes/2026-10-20-researcher-dysts-equations.md), [2026-10-23-researcher-dysts-tables.md](notes/2026-10-23-researcher-dysts-tables.md) | What the Dysts collection contains |
| [2026-10-23-researcher-dysts-lyapunov-script.md](notes/2026-10-23-researcher-dysts-lyapunov-script.md), [2026-10-23-math-chua-attribution.md](notes/2026-10-23-math-chua-attribution.md) | Why its Chua exponent differs |
| [2026-10-23-math-benchmark-mapping.md](notes/2026-10-23-math-benchmark-mapping.md) | How its forecasting benchmark relates to the study |

## Phase I (paused)

| File | Content |
|---|---|
| [2026-10-25-phase-i-preregistration-draft.md](notes/2026-10-25-phase-i-preregistration-draft.md) | Draft plan of a second sealed study |
| [2026-10-25-preregistration-math-points.md](notes/2026-10-25-preregistration-math-points.md) | Its open mathematical points |

## Phase J: which conditions carry information

| File | Content |
|---|---|
| [2026-10-26-phase-j-lpc-contribution-plan.md](notes/2026-10-26-phase-j-lpc-contribution-plan.md) | The plan |
| [2026-10-26-phase-j-math-spec.md](notes/2026-10-26-phase-j-math-spec.md) | The mathematical definition of each quantity |
| [2026-10-26-phase-j-quick-look.md](notes/2026-10-26-phase-j-quick-look.md), [2026-10-26-phase-j-exploration-report.md](notes/2026-10-26-phase-j-exploration-report.md) | First results on development seeds |
| [2026-10-26-phase-j-r-measurement.md](notes/2026-10-26-phase-j-r-measurement.md) | Measurement that sets the replication rule |
| [2026-10-26-phase-j-freeze.md](notes/2026-10-26-phase-j-freeze.md), [2026-10-26-phase-j-report.md](notes/2026-10-26-phase-j-report.md) | Frozen analysis, and its result on held-out development seeds |
| [2026-10-27-phase-j-confirmatory-plan.md](notes/2026-10-27-phase-j-confirmatory-plan.md), [2026-10-27-phase-j-rehearsal.md](notes/2026-10-27-phase-j-rehearsal.md) | Plan and rehearsal of the sealed round |
| [2026-10-28-phase-j-confirmatory-report.md](notes/2026-10-28-phase-j-confirmatory-report.md) | Report of the sealed round. The official text is `promoted/phase-J/report.md` |
| [2026-10-29-phase-j-interpretation-guide.md](notes/2026-10-29-phase-j-interpretation-guide.md) | What each claim permits you to say |
| [2026-10-28-phase-j-figures/](notes/2026-10-28-phase-j-figures/) | Figures for presentations |

## Texts for the science fair

| File | Content |
|---|---|
| [2026-10-19-research-statement-draft.md](notes/2026-10-19-research-statement-draft.md), [v2](notes/2026-10-23-research-statement-v2.md), [v3](notes/2026-10-23-research-statement-v3.md) | Three versions of the research statement |
| [2026-10-19-prelim-poster-outline.md](notes/2026-10-19-prelim-poster-outline.md), [v2](notes/2026-10-23-poster-outline-v2.md), [v3](notes/2026-10-23-poster-outline-v3.md) | Three versions of the poster outline |
| [2026-10-23-appendix-a-development.md](notes/2026-10-23-appendix-a-development.md), [2026-10-23-appendix-a-standalone.md](notes/2026-10-23-appendix-a-standalone.md) | Two forms of the appendix with development results |
| [2026-10-23-review-final-materials.md](notes/2026-10-23-review-final-materials.md) | Review of these texts |
| [2026-10-20-claude-doc-update-brief.md](notes/2026-10-20-claude-doc-update-brief.md) | Instructions for the update of the shared design document |

## Unit files

The files with `review` in the name hold the reviews of a unit. The files `GATE-*` list the full test runs before a merge or a freeze.

| Units | Topic |
|---|---|
| WU-0001 | Seeds and provenance |
| WU-0002 | Change of the code to design version 3 |
| WU-0003 | Rehearsal on development seeds, with the runs R0 to R6 |
| WU-0004 | Freeze |
| WU-0005 | Checks of the numerical methods, and the iteration study |
| WU-0006 | Simulations of the statistical methods |
| WU-0007 | Lyapunov exponents compared with published values |
| WU-0008 | Uncertainty budget of the report |
| WU-0009 to WU-0013 | First commit, test levels, test selection, run scripts, audit of the first tests |
| WU-0014 | Comparison of the code with design version 3 |
| WU-0015 to WU-0018 | Sealed run, repeat run, report and promotion |
| WU-0020 | Preliminary findings |
| WU-0021 to WU-0026 | More systems, and more development seeds |
| WU-0033, WU-0034 | Official copy of the report and its figures |

Later units have no file of their own. Their record is in the notes and in the old [roadmap](workflow/ROADMAP-2026-12-22.md). The [work queue](records/work/queue.md) shows the order of the work until then.

## Other records

| File | Content |
|---|---|
| [2026-10-10-def-0007-tests.md](records/audits/2026-10-10-def-0007-tests.md) | Audit of the first 14 tests |
| [2026-10-18-freeze.md](records/audits/2026-10-18-freeze.md) | Audit before the freeze |
| [2026-10-28-phase-j-confirmatory.md](records/audits/2026-10-28-phase-j-confirmatory.md) | Audit of the phase J result |
| [records/phase-j-regen/](records/phase-j-regen/) | Differences between the phase J runs and their repeat runs |
| [DEVELOPMENT_WORKFLOW-2026-12-22.md](workflow/DEVELOPMENT_WORKFLOW-2026-12-22.md) | The old procedure |
| [ROADMAP-2026-12-22.md](workflow/ROADMAP-2026-12-22.md) | The old plan, with all tasks and registers |
