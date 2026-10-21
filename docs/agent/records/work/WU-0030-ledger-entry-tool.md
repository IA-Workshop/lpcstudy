# WU-0030: One-command ledger entry tool

| Field | Value |
| --- | --- |
| Status | in review (branch `wu/ledger-tool`, from develop cfe9608; not merged) |
| Class | CSQ3 development |
| Agent(s) | claude-sonnet-5-5 |
| Estimate | about 1 agent hour |

## Plan (written before execution)

- **Why.** Pre-promotion audit M2: a ledger entry was not made on time because `ledger.py append` needs six options, a JSON `--data` string and a separate commit.
- **Scope.**
  - **In:** `tools/enter.py` and `tools/enter.sh` (wrapper); `tests/unit/test_tools_enter.py`; README section "Entering a ledger entry (owner)"; this record and the queue row.
  - **Out:** any change to `tools/ledger.py` (its output format stays exactly as it is); any real ledger entry; `decisions.md` edits (the tool prints a reminder); anything on `main`.
- **Design.** `enter.sh <type> "<text>" [--decision DEC-n] [--quote ...] [--date D] [--retroactive] [--authority ...] [--files ...] [--data JSON] [--dry-run] [--no-commit]`.
  - Root is the tree the script lives in (works from any cwd).
  - Rule: runs only when that tree's branch is `develop` (the develop worktree is where entries are made; `main` receives the ledger by the sync copy command, work-unit branches never).
  - Refuses if the ledger file has uncommitted edits; runs `verify` before and after; commits the ledger file only (`git commit -- <ledger>`), message `Ledger: <type> <text>`, no agent trailer (the owner is the author, as in the existing ledger commits).
  - Actor defaults to git `user.name`, role `human owner`, authority `PRIME.1` plus the decision id. The tool holds no authority (GOV.38).
  - `--retroactive` requires `--date`; it writes `entered_after_run: true`, `act_date`, `entered_on` (the seq 15 marker, plus the two dates), and appends "recorded after the act" to the summary.
- **Definition of done.** The tests below pass; the README section exists; a dry run prints the exact command.
- **Acceptance criteria (fixed now).** Exit 0 and no write on `--dry-run`; exit 1 with a message on any branch but `develop`, on a broken chain, a dirty ledger file, a bad or future date, a missing `--date` with `--retroactive`, bad `--data` or multi-line text; real entry has the literal fields; only the ledger file is committed; verify is called before and after append, in that order.
- **Affected checks.** `tests/unit/test_tools_enter.py` (blast radius by `tools/test_impact.py`).

## Log

- Tests run on temp git repositories holding copies of the tools; the real ledger is never read or written by a test or by this work.

## Review

- **Reviewer:** pending
- **Findings and resolution:**

## Audit

- Notes for successors: if the sealed-seed or ledger rules change who may append which type, the tool needs no change (it holds no authority); update the README recipe only.

### Log entries

- Blast radius: `tools/test_impact.py --base cfe9608 --explain` (base = the branch point, since main has diverged from develop): `tests/unit/test_tools_enter.py` only (rule: a tool's own test file; README, queue and record are docs). Run once: `tools/run_tests.sh unit tests/unit/test_tools_enter.py`.
- §4.9 checklist: set computed by the tool; run once; no code change since planning other than as logged; CPU only; no GPU; no seed; no real ledger touched.
