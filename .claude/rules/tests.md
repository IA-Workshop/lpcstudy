---
paths:
  - "tests/**"
---

# Test rules (VV.7, LPC.PC.21, NVVUQ.5–7)

- **Docstring.** Every test's docstring states the behavior it fixes, its **reference**, and the **justification of its tolerance**.
- **Regression guards.** A test against the code's own earlier output is a regression guard: name it `test_regression_*` and say so. It is not correctness evidence.
- **Fix the code, not the test.** Never loosen a tolerance, change a reference or skip a test to make it pass. If the test itself is wrong, correct it and say so in the commit message and the pull request.
- **Statistical tests** use fixed seeds and enough replications that their own Monte Carlo error is below the tolerance. State that error in the test.
- **Layout and tiers.** A test file in `tests/unit/` covers one module or one folder of `lpc/` or `lpcstudy/`, and its imports name them. `tests/unit/` has the folders `lpc`, `lpcstudy`, `tools` and `repository` (rules for the whole repository). The folder sets the tier. A unit test takes at most about 5 s. Longer ones go to `integration` or `slow`.
- **Smoke runs.** An integration test that only reads a smoke run uses the `shared_smoke` fixture. Do not start another run.
