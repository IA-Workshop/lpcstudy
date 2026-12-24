---
name: review
description: "Independent review of the current branch, or of a scope the owner names, by the reviewer agent in a fresh context. Use when the owner asks, or before a merge that changes a verdict, a statistic, an acceptance criterion or seed handling."
argument-hint: "[scope]"
context: fork
agent: reviewer
background: false
---

Review this scope: **$ARGUMENTS** (if empty, the current branch against `main`).

Changed files:
!`git diff --stat main...HEAD`

Affected tests:
!`python3 tools/test_impact.py --explain`

Return your findings to the caller, most serious first. Do not write a review file.
