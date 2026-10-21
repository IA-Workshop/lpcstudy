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

- **Reviewer:** `reviewer`, claude-opus-5-5, fresh context, round 1, on commit 3754df5 (diff cfe9608..3754df5).
- **Tests.** Blast radius from `tools/test_impact.py --base cfe9608 --explain`: `tests/unit/test_tools_enter.py` only. Run once with `tools/run_tests.sh unit tests/unit/test_tools_enter.py`: `10 passed in 1.22s`. I ran the README examples with `--dry-run` only, on a throwaway copy of the repository in the scratchpad, from cwd `/`. All four exited 0, and the copy kept a clean status and one commit. The real ledger was not touched.
- **Checked and found sound:**
  - `tools/ledger.py` is unchanged.
  - No `shell=True`. Every argument goes to `subprocess.run` as a list.
  - The wrapper `exec python3 -I "$(dirname "$(readlink -f ...)")/enter.py" "$@"` quotes every argument, resolves symlinks and works from any cwd. A probe text holding `$(touch ...)`, backticks and `;` ran nothing.
  - The branch must be `develop`: `main`, a work-unit branch and a detached HEAD are all refused.
  - A dirty ledger file is refused.
  - The order is verify, append, verify.
  - `git commit -- <ledger>` commits only the ledger and leaves other staged files staged.
  - The date check is strict. Future dates, impossible dates and non-ASCII digits are refused.
  - `--retroactive` requires `--date`, and it writes `entered_after_run: true`, the seq 15 marker. `act_date` and `entered_on` replace seq 15's `run_started`, as the plan states.
  - The tool commits as the owner with no agent trailer, which matches the eight earlier `Ledger:` commits. The WU commit carries `Agent: claude-sonnet-5-5`.
- **Owner checkpoint:** this is governance tooling: it writes ledger entries under the owner's name. It needs owner review before freeze. The R2 fix needs an owner edit of `.claude/settings.json`.
- **Findings and resolution:**
  - **R1 (major). `--data` keys are silently overwritten.**
    - **Where:** `tools/enter.py:124-144`.
    - **What:** `data.update(extra)` runs first. Then `quote`, `source`, `entered_after_run`, `act_date`, `entered_on` and `ruled_on` are set unconditionally, which overwrites any value of the same key from `--data`. I reproduced this: `--data '{"quote":"from data","ruled_on":"2020-01-01"}' --quote 'x'` writes quote `x` and `ruled_on` = today.
    - **Why it matters:** this is a silent replacement (PRIME.4). In an append-only record it is permanent: an owner who puts the act date in `--data` instead of `--date` gets today's date recorded.
    - **Fix:** exit 1, naming the key, when `--data` holds a key the tool sets itself. Add a test that asserts the refusal message and that nothing is written.
  - **R2 (major). The tool gives an agent a way round the ask gate on `ledger.py append`.**
    - **Where:** `.claude/settings.json:54-55` together with `tools/enter.py:180,184-188,196`.
    - **What:**
      - The settings put `python3 tools/ledger.py append *` on the `ask` list. `tools/enter.sh` and `tools/enter.py` are on no list, and `enter.py` calls `ledger.py append` through a subprocess, so the ask rule never matches.
      - The actor defaults to `git user.name`. In this repository that is the owner's name for agent commits too (3754df5 is authored by Brian J. McDermott). The role defaults to "human owner".
      - When stdin is not a TTY, an agent's case, a `ruling` with no `--quote` goes ahead with only a stderr note (verified).
      - So an agent invocation would record an owner act under the owner's name, against PRIME.1 ("An agent MAY draft and propose these acts and NEVER performs them") and the tool's own GOV.38 claim.
    - **Fix:**
      - (a) Owner: add `Bash(tools/enter.sh *)`, `Bash(bash tools/enter.sh *)`, `Bash(python3 tools/enter.py *)` and `Bash(python tools/enter.py *)` to `ask`. Absolute-path forms need covering too, or a hook.
      - (b) Code: when stdin is not a TTY and this is not a dry run, do not default `--actor` or `--role`. Require both explicitly, so that nothing is attributed to the owner by default. The tests pass them.
  - **R3 (minor). The dry run is not a faithful preview.**
    - **Where:** `tools/enter.py:190-195`.
    - **What:**
      - The dry run exits 0 for input the real run refuses. An unknown type (`bogus`) and a missing `--files NOPE.md` both passed in my probe.
      - The printed command is quoted with `json.dumps` (`:193`), which is not shell quoting. `$(...)`, backticks and `$HOME` stay live inside the double quotes if the owner copies the line.
    - **Why it matters:** the plan's definition of done says "a dry run prints the exact command".
    - **Fix:**
      - Check the type against the ledger's type list and that each `--files` path is a file before the dry-run return. Keep `ledger.py` unchanged; reading its `TYPES` is enough.
      - Print the command with `shlex.join`.
  - **R4 (minor). The refusal tests do not pin the cause.**
    - **Where:** `tests/unit/test_tools_enter.py:150-157` (dates), `:204-211` (bad `--data`, multi-line text) and `:195-201` (dirty ledger).
    - **What:**
      - These tests assert only the exit code. Every refusal exits 1, so a test still passes if the tool refuses for an unrelated reason, such as a verify failure or the dirty-file check.
      - The dirty-ledger test does not assert that HEAD and the ledger are unchanged.
    - **Fix:**
      - Assert a message fragment for each case, for example "in the future", "not a real date", "must look like", "--data", "one non-empty line" and "uncommitted".
      - Assert HEAD is unchanged in the dirty-ledger test.
  - **R5 (minor). The message after a failed commit misleads.**
    - **Where:** `tools/enter.py:202-205`.
    - **What:** if `git commit` fails after a good append and verify (a merge in progress, or a hook), the tool prints only git's error. The entry stays appended but uncommitted, and the next run refuses it as "uncommitted changes".
    - **Why it matters:** the owner is not told the entry exists, and that invites a duplicate entry later. This is the M2 failure mode the tool exists to remove.
    - **Fix:** on commit failure, say "entry N appended and verified, NOT committed; commit `<ledger>` and do not re-run".
  - **R6 (minor). The sync hint always copies ROADMAP.md to main.**
    - **Where:** `tools/enter.py:42-46`, printed after every entry, and the README rule.
    - **What:** for an entry that does not hash ROADMAP.md, the hint carries develop's ROADMAP.md edits, not yet amended in the ledger, onto `main`.
    - **Why it matters:** `main` is reserved for owner-authorized, fully green content.
    - **Fix:** name ROADMAP.md, and each other `--files` path, in the hint only when the entry hashes it. Otherwise copy the ledger file alone.
- **Verdict:** `changes required` (6 findings: 2 major, 4 minor). R1 and R2 must be fixed before merge. The R2(a) settings edit is the owner's.

### Fix round 1 (answers to R1-R6)

- **R1** fixed in the fix-round commit: `--data` holding quote, source, ruled_on, act_date, entered_on or entered_after_run exits 1 naming the key; test `test_data_keys_never_overwritten`.
- **R2** (b) fixed: without a terminal `--actor` and `--role` are required (no defaults) and a quote-requiring type without `--quote` is an error; test `test_non_terminal_needs_actor_role_and_quote`. (a) is the owner's file and was not edited. **Owner action:** add to the `ask` list of `.claude/settings.json`: `"Bash(tools/enter.sh *)"`, `"Bash(bash tools/enter.sh *)"`, `"Bash(python3 tools/enter.py *)"`, `"Bash(python tools/enter.py *)"` (and absolute-path forms). Also in the README.
- **R3** fixed: unknown type (read from `ledger.py` `TYPES`) and missing `--files` path refused before the dry-run return; command printed with `shlex.join`; test `test_dry_run_refuses_what_real_run_refuses`.
- **R4** fixed: each refusal test asserts a message fragment; the dirty-ledger test asserts HEAD and entry count unchanged.
- **R5** fixed: a failed `git add` or `git commit` after a good append prints "entry appended and verified, but NOT committed ... do NOT re-run"; test with a failing pre-commit hook.
- **R6** fixed: the sync hint copies the ledger plus only the `--files` the entry hashes; README updated; test `test_sync_hint_names_only_hashed_files`.
- Test change that is a spec change, not a loosened tolerance: the main-sync expectation in `test_ruling_appends...` now says the ledger alone (R6). Test helper passes `--actor`/`--role` (R2b).
- Blast radius unchanged (`tests/unit/test_tools_enter.py`); one `--lf` rerun of 2 helper-test failures after fixing the test stand-in, then the file once: see summary below.

### Re-review round 1 (reviewer, claude-opus-5-5, diff 9707db1..af49384)

- **Tests.** Same blast radius. Run once with `tools/run_tests.sh unit tests/unit/test_tools_enter.py`: `15 passed in 2.06s`. I also probed with `--dry-run` only, on a throwaway copy of the repository, with stdin not a terminal. The copy's ledger was unchanged and it had no new commit.
- **R1: resolved.** `SELF_KEYS` clashes exit 1 and name the key (`enter.py:149-154`). In the probe, `--data '{"ruled_on":"2020-01-01"}'` was refused. Unrelated keys such as `run` are still merged.
- **R2(b): resolved.** Without a terminal, the tool refuses unless `--actor` and `--role` are both given (`enter.py:190-195`), and a quote-requiring type without `--quote` is an error. The probe confirmed that nothing is attributed to the owner by default.
- **R2(a): open, owner action.** The `.claude/settings.json` `ask` entries are not yet added. The developer could not make this edit and correctly did not. The lines are listed in the README and in the fix-round notes. This must be done before merge.
- **R3: resolved.**
  - The type is checked against `ledger.py` `TYPES`, and each `--files` path is checked, before the dry-run return.
  - The command is printed with `shlex.join`. In the probe, the JSON and the multi-word arguments came out single-quoted, so they are inert if pasted.
  - Loading `ledger.py` through `importlib` runs only its definitions. `main()` sits behind `if __name__ == "__main__"`, and the module name is `ledger_types`. The only side effect is `tools/__pycache__/ledger.*.pyc`, which `.gitignore:3` ignores.
- **R4: resolved.** Each refusal test now asserts its own message fragment. The dirty-ledger test asserts HEAD and the entry count are unchanged.
- **R5: resolved.** A failure of `git add` or `git commit` after the append now gives the "appended and verified, but NOT committed ... do NOT re-run" message, exit 1. The test uses a real failing pre-commit hook and checks that the chain is intact with 2 entries.
- **R6: resolved.** `sync_hint(args.files)` names the ledger plus only the hashed files. The README rule matches.
- **The two test edits do not loosen anything:**
  - The sync-hint expectation is now the ledger alone, anchored with `\n`. That is stricter and follows the R6 specification.
  - The stand-in `ledger.py` defines `TYPES` and logs only under `__main__`. Without that, the `ledger_types()` import would log a spurious call. The exact-order assertion `["verify", "append", "verify"]` is unchanged.
  - The develop-branch refusal test now asserts a more specific message.
  - The helper's default `--actor`/`--role` is required by R2(b). The bare-invocation test checks the refusal itself.
- **R7 (minor, non-blocking, new). The `enter()` helper does not pin stdin.**
  - **Where:** `tests/unit/test_tools_enter.py:63-74`.
  - **What:** the helper does not pass `stdin=subprocess.DEVNULL`. Under `pytest -s` from a terminal, `no_quote = enter(root, "ruling", "x")` would take the interactive path and block on `input()`. The test is correct today only because pytest's default fd capture redirects stdin. `run_tests.sh` refuses `-s`, but `python -m pytest *` is on the allow list.
  - **Fix:** pass `stdin=subprocess.DEVNULL` in `enter()`.
- **Verdict:** `approve`. R1, R2(b) and R3-R6 are resolved, and no defect was introduced. R7 is optional. Merge waits on the owner action R2(a), the settings `ask` entries. The owner checkpoint still applies: governance tooling needs owner review before freeze.

## Audit

- Notes for successors: if the sealed-seed or ledger rules change who may append which type, the tool needs no change (it holds no authority); update the README recipe only.

### Log entries

- Blast radius: `tools/test_impact.py --base cfe9608 --explain` (base = the branch point, since main has diverged from develop): `tests/unit/test_tools_enter.py` only (rule: a tool's own test file; README, queue and record are docs). Run once: `tools/run_tests.sh unit tests/unit/test_tools_enter.py`.
- §4.9 checklist: set computed by the tool; run once; no code change since planning other than as logged; CPU only; no GPU; no seed; no real ledger touched.
