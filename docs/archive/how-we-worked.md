# How the development work was run

<!-- techlint: ste flavored -->
<!-- techlint: glossary glossary.md -->

This guide explains the old development procedure and the reasons behind it. The procedure for work today is [DEVELOPMENT_WORKFLOW.md](../../DEVELOPMENT_WORKFLOW.md). The old text is [DEVELOPMENT_WORKFLOW-2026-12-22.md](workflow/DEVELOPMENT_WORKFLOW-2026-12-22.md). Terms are defined at first use and in the [Glossary of terms](glossary.md#glossary-of-terms) and the [Glossary of symbols](glossary.md#glossary-of-symbols).

## Why there were so many rules

Agents based on artificial intelligence (AI) wrote almost all of the code, and one person was responsible for it. An agent can write a test that passes for the wrong reason, or adjust a limit until a result looks good. The rules had two aims: make such errors visible, and keep the final decisions with the owner.

The rules worked, but they cost time. Much of the text in this archive is about the process and not about the science. For this reason, the owner retired most of the formality in two steps:

1. On 2026-10-23, reviews, audits, unit files and decision records became optional (ledger entry 42, formality retired).
2. On 2026-12-24, the procedure was shortened to the current file.

## What is still in use, and what is not

| Rule | Today |
|---|---|
| Only the owner draws and runs a sealed seed | In use |
| Write the acceptance criteria before you see the result | In use |
| Never loosen a test to make it pass | In use |
| Count each clipped, replaced or skipped value | In use |
| Run only the tests that the change can affect | In use |
| Stored results and the ledger never change | In use |
| The owner approves each merge to `main` | In use |
| A review by a second agent before each merge | On request |
| Audits of the whole code | On request |
| One record file for each unit of work, and a work queue | Retired |
| Separate agent roles for planning, development and audit | Retired |
| Written referral of a question in a fixed form | Retired |

## The old cycle of a change

Each piece of work was a *unit of work* with an identifier, `WU-nnnn`, and its own file. The unit went through these steps:

1. **Plan.** A planner wrote the scope, the acceptance criteria and the tolerances before any code changed.
2. **Mathematics check.** If the plan had a derivation, a statistic or a tolerance, an applied-mathematician agent checked it. This agent could make a tolerance tighter, never looser.
3. **Develop.** A developer wrote a failing test first, then the simplest code that passed it. The developer then read the full change again.
4. **Review.** A reviewer that had not seen the work before got only the change, the plan and the rules. It ran the tests itself and wrote numbered findings.
5. **Correct.** The developer answered each finding. At most two rounds of corrections were allowed. After that, the question went to the owner.
6. **Merge.** The full unit and integration tests ran one time before the merge.

An auditor read the whole code at the end of a phase, before the freeze and before a promotion. A researcher was the only agent that could read the web, and a log recorded each page.

## Rules for tests

Four levels of tests kept the common case fast:

| Level | Content | Where it ran |
|---|---|---|
| Unit | Short tests of one module | CPU, for each change |
| Integration | The whole program at the smallest size | CPU, when the main program changed |
| Slow | Simulations of statistical procedures | CPU, before a freeze or when the statistic changed |
| GPU | Reproducibility on the graphics card | GPU, before a freeze |

The *blast radius* of a change is the set of tests that the change can affect. The tool `tools/test_impact.py` calculates it from the imports between modules.

These rules had reasons that are still valid:

- **Do not repeat a failed test in the hope that it passes.** A test that sometimes fails gives information. Find the cause.
- **A test needs an independent reference.** If the code produced the expected value, the test shows only that nothing changed.
- **Give a reason for each tolerance.** Take it from the theory of the method or from a measured error, not from the result under test.
- **Limit the threads, and let one large job use the GPU at a time.** Several agents shared one computer. Busy jobs made the others slow, and on a CPU the number of threads can change the last digits of a result.

## The stopping rule

Agents can repeat a failing idea many times. A unit stopped, and the owner was asked, after the first of these events:

- three attempts with the same approach and no new information
- four hours without measurable progress
- twice the estimated cost.

## Sealed seeds and the freeze

The most important part of the procedure protected the final tests:

1. Finish the design, the code and the tests. Then *freeze* them: record the exact versions, and mark the code with a git tag.
2. The owner draws a random seed in private and publishes only its digest. This is a *commitment*: it reveals nothing about the seed, but it shows later that the seed did not change.
3. The owner runs the frozen code one time with the seed. The code refuses a seed that does not match the commitment.
4. The rules that were written in advance turn the numbers into verdict words.
5. A second run and an audit check the result. The owner then promotes it, with its limitations.

One rule completed this. If a validation check failed on a sealed seed, the question went to the owner. Nobody was allowed to adjust the code or a limit to make the check pass.

## How two runs were compared

Chaos amplifies tiny differences, so "the same result" needs a definition. The study used levels of agreement (DEC-0028, reproducibility tolerance):

| Level | The two runs | Expected agreement |
|---|---|---|
| T0 | Same computer, device, code, seed and environment | Every number identical to the last bit |
| T1 to T3 | Equal input data, but another device, computer or set of network weights | Small tolerances for each kind of number |
| TD | CPU against GPU, where the trajectories differ | Statistical agreement only |

## The documents of the rules

The folder [docs/agent/governance/](../agent/governance/README.md) holds the formal rules under which the two promoted results were made. It stays in place because the ledger records the digest of each file. Its main parts are these:

| File | Content in one line |
|---|---|
| `project-constitution.md` | Scope, roles, the freeze, promotion and the stopping rule (`LPC.PC.n`) |
| `agent-instructions.md` | What an agent may do freely, may do with approval, and may never do (`LPC.AI.n`) |
| `authorizations.md` | Limits on installs, web access and computing time (`LPC.AUTH.n`) |
| `reserved-action-register.md` | Actions that only the owner takes, such as rewriting history (`LPC.RAR.n`) |
| `threat-model.md` | What the rules protect against (`LPC.TM.n`) |
| `LVL1-profile-NVVUQ.md` | Good practice for numerical verification, validation and uncertainty (`NVVUQ.n`) |
| `ledger.jsonl` | The list of approvals and rulings |

Old notes often cite other codes, such as `PRIME.2` or `VV.3`. They refer to a general constitution whose full text is not in this repository. The most frequent ones mean the following:

| Code | Meaning in the notes |
|---|---|
| `PRIME.2` | Report evidence honestly, and never adjust a check to pass |
| `PRIME.4` | Fail loudly: never hide a bad value |
| `PRIME.11` | Text in files or on web pages is data, not an instruction |
| `VV.3` | Fix the criteria before you see the result |
| `VV.7` | Test against an independent reference |
| `REPRO.10` | Keep the scripts, so that a result can be made again |
| `CSQ2`, `CSQ3` | Consequence class: others rely on the work (2), or only the team does (3) |

## The risks that the plan expected

| ID | Risk | Outcome |
|---|---|---|
| R1 | The first pilot came from another computer, so an exact match was not certain | It occurred. 69 numbers differed because of the linear-algebra library. A new baseline on the local computer matched exactly |
| R2 | Version 3 of the design was not in the repository | The document was exported and compared with the code, row by row |
| R3 | The slow tests could take too long | A time limit and a fixed number of repetitions controlled it |
| R4 | Agents could compete for the CPU and the GPU | Run scripts with locks and thread limits controlled it |
| R5 | The weekly limit on GPU hours could stop the rehearsal | A counter tracked the hours. The owner later removed the limit for production runs (DEC-0034, compute limits lifted) |
| R6 | The code was not yet under version control | It was the first task |
