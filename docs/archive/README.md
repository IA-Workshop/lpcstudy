# Archive of the closed development records

<!-- techlint: ste flavored -->
<!-- techlint: glossary glossary.md -->
<!-- techlint: allow ROADMAP -->

This folder holds the old notes, plans, work records and procedures of the local predictability conditions (LPC) study. Coding agents, which are programs based on artificial intelligence (AI), wrote most of them between October and December 2026. The records are closed: they show how the study was made, and they give no instructions for work today.

Read the guides first. They explain the content of about 700 files in plain language. The original files are here too, unchanged, for a reader who needs the exact wording or the evidence. Terms are defined at first use and in the [Glossary of terms](glossary.md#glossary-of-terms) and the [Glossary of symbols](glossary.md#glossary-of-symbols).

## The guides

| Guide | Question that it answers |
|---|---|
| [study-history.md](study-history.md) | What did the team do, in what order, and why? |
| [how-we-worked.md](how-we-worked.md) | How were code changes planned, tested, reviewed and approved, and what is still in use? |
| [decisions-and-defects.md](decisions-and-defects.md) | What was decided, what went wrong, and how did each case end? |
| [technical-lessons.md](technical-lessons.md) | What did the team learn about chaos, numerical methods, statistics and reproducibility? |
| [file-index.md](file-index.md) | Which original file covers a given topic? |
| [glossary.md](glossary.md) | What does a term, an identifier or a symbol mean? |

Some subjects have a better home outside the archive:

- The results and how to read them: [docs/results_guide.md](../results_guide.md).
- The design of the study: [docs/study/](../study/).
- The current status and the current procedure: [ROADMAP.md](../../ROADMAP.md) and [DEVELOPMENT_WORKFLOW.md](../../DEVELOPMENT_WORKFLOW.md).

## Where the original files are

| Folder | Content |
|---|---|
| `notes/` | Plans, mathematical analyses, literature searches, drafts and reports, with their scripts and logs. The name of each file starts with its date |
| `records/work/` | One file for each unit of work (`WU-nnnn`): its plan, log and review |
| `records/audits/` | Independent audits of the code and the results |
| `records/phase-j-regen/` | Comparison of the phase J runs with their repeat runs |
| `records/network-log.jsonl` | List of the web pages that the agents read |
| `workflow/` | The development procedure and the roadmap, as they stood on 2026-12-22 |

## How to find a file from an old path

Older files, stored reports and the ledger name these files by their old paths. Those texts are records, so they were not corrected. Use these rules:

| Old path | New path |
|---|---|
| `docs/agent/notes/X` | `docs/archive/notes/X`, unless X is in the table below |
| `docs/agent/records/X` | `docs/archive/records/X`, unless X is in the table below |
| `docs/agent/archive/X` | `docs/archive/workflow/X` |

The findings document of CONF-1 can be checked against the stored results, but its list of sources holds the old path of one file. Thus `tools/findings_build.py check` needs the option `--td` with the new path. The main [README](../../README.md#how-the-results-were-checked) gives the command. The source lists of the three development documents name old work folders, so each path must be given.

Two notes have a recorded digest in ledger entry 39 (the CONF-1 promotion proposal): `2026-10-20-prelim-findings-conf1.md` and `2026-10-22-promotion-proposal.md`. A *digest* is a short code that changes when any byte of a file changes. The move did not change any byte, so the digests still match.

## What stayed in place

Tools, tests or the ledger find these files by their exact path. They are still in `docs/agent/`:

| Path | Why it stays |
|---|---|
| `docs/agent/governance/` | It holds the ledger and the rules whose digests the ledger records. `tools/ledger.py` reads them by path |
| `docs/agent/notes/rq5/` | The code freeze of the RQ5 campaign checks files in this folder |
| `docs/agent/records/decisions.md` and `defects.md` | Code comments and tests refer to their entries. New defects of a stored result are still added |
| `docs/agent/records/results-manifest.md`, `dependencies.md` and `incidents.md` | These lists are still in use |
| `docs/agent/notes/2026-12-24-*` and later notes | They belong to current work |

## How to cite the archive

- Cite the original file for a fact, not the guide. The guides are summaries, and they decide nothing.
- Do not edit the original files. Correct a mistake in a guide.
- Keep the label of a number. A number from a *development seed* (`DEV-n`), a random seed used for exploration, is not a test of a hypothesis. Never put it beside a sealed result.
