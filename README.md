# lpcstudy: when to trust the past, and when the physics

<!-- techlint: ste flavored -->
<!-- techlint: allow DEV REPRODUCE ROADMAP CONF-1 -->

Some moments in chaos are easier to forecast than others. This project measures why, and uses the answer to combine two kinds of forecast. It is a science-fair study in mathematics, with its code, its data and its results.

## The idea

Suppose that you measure one quantity of a chaotic system, with some noise. There are two natural ways to forecast it:

- **Copy the past.** Find the past moment that looks most like the present one, and copy what happened next.
- **Solve the equations.** Estimate the full state of the system, and solve its equations from there.

Which one can you trust at this moment, and for how long? The study asks four questions about each moment. The answers are the four *local predictability conditions* (LPC):

| Question | Condition | If the answer is bad |
|---|---|---|
| Have we been here before? | recurrence | The copied past starts far from the truth |
| Do we know exactly where we are? | observability | The equations start from a wrong state |
| How fast do small errors grow? | instability | Both forecasts fail sooner |
| Can a little noise fool us? | noise sensitivity | Noise makes us copy a different past |

The page [The method](docs/method.md) explains each step, with the formulas and the place of each one in the code.

## Try it

You need Linux and Python 3.13.

```bash
git clone https://github.com/IA-Workshop/lpcstudy.git
cd lpcstudy
uv venv --python 3.13          # or: python3.13 -m venv .venv
source .venv/bin/activate
uv pip install -e .            # or: pip install -e .
python examples/first_forecast.py
```

The example takes less than a minute. It measures the four conditions at 400 moments of a chaotic system, and compares the two forecasts. [The examples page](examples/README.md) shows its output and how to read it.

## What the study found

The study used three simulated systems (Lorenz-63, Rössler and Chua's circuit) with exact equations. It has two *confirmatory results*: tests whose design was written down and frozen before the data existed.

**CONF-1 tested the theory of the best mix** (2026-10-23). Its three primary hypotheses are:

| Hypothesis | Prediction | Result |
|---|---|---|
| H2a | If the starting errors are known, the best mix does not depend on how fast errors grow | **not supported** |
| H2b | The copied past earns more weight if the signal is noisier or the record is longer | **supported** |
| H3c | A few groups of moments are almost as good as the formula for each moment | **inconclusive** |

**Phase J tested which conditions carry information** (2026-10-28). Instability helps most to predict how long a forecast lasts, and observability also helps. Noise sensitivity adds almost nothing to that prediction. These claims were confirmed on each system. One claim about the mix, J-A4 (the raw signal alone sets a better mix than the four conditions on Lorenz-63), was not confirmed.

"Not supported" does not mean "disproved", and "inconclusive" does not mean "no effect". The results hold for these three systems and exact equations. They do not show the same for real data. The [results guide](docs/results_guide.md) gives every claim, verdict and limit, and the common misreadings.

## Reproduce the results

```bash
tools/check_results.sh
```

This command rebuilds the reported verdicts from the stored records in a few seconds. [REPRODUCE.md](REPRODUCE.md) tells you how to repeat the study on new data and how long that takes. It also explains why other people cannot make an exact repeat at this time.

## Where things are

| If you want to | Go to |
|---|---|
| Understand the method | [docs/method.md](docs/method.md) |
| Read the results | [docs/results_guide.md](docs/results_guide.md), then the reports in [promoted/CONF-1](promoted/CONF-1/report.md) and [promoted/phase-J](promoted/phase-J/report.md) |
| Repeat the results | [REPRODUCE.md](REPRODUCE.md) |
| Find a function in the code | [docs/code_map.md](docs/code_map.md) |
| Read the exact design | [docs/study/proposal_and_methods_v3.md](docs/study/proposal_and_methods_v3.md) and the [phase J plan](docs/study/preregistration_phase_j.md) |
| See what is planned next | [ROADMAP.md](ROADMAP.md) |
| Change the code | [DEVELOPMENT_WORKFLOW.md](DEVELOPMENT_WORKFLOW.md) |
| Read the history of the study | [docs/archive/README.md](docs/archive/README.md) |

The folders of the repository are:

| Folder | Contents |
|---|---|
| `lpc/` | The method: the four conditions, the two forecasts and the mix |
| `lpcstudy/` | The study that tests the method |
| `examples/` | Short programs to start with |
| `docs/` | The explanations, the design documents and the archive |
| `promoted/` | The official results. These files never change |
| `runs/confirmatory/` | The complete output of the CONF-1 runs |
| `seeds/` | The public random seeds for exploration |
| `tests/` | The tests of the code |
| `tools/` | Programs to run, compare and check the study |

## Names in the code

The code and the study documents use short names. The forecast that copies the past is *context parroting* (CP). The forecast that solves the equations is *latent-state propagation* (PLP). The weight *w* is always the weight on CP. Time is in steps. One *Lyapunov time* (LT) is 30 steps. In that time, a small error grows by a factor of about 2.7 on average.

## License

The [MIT License](LICENSE) applies to this repository. You may use, change and share the code if you keep the copyright notice.

## Glossary of terms

The [method page](docs/method.md#glossary-of-terms) and the [results guide](docs/results_guide.md#glossary-of-terms) have longer glossaries.

| Term | Definition | First use |
|---|---|---|
| confirmatory result | The result of a test whose design was written down and frozen before the data existed. | [What the study found](#what-the-study-found) |
| CONF-1 | The first confirmatory result, a test of the theory of the best mix. | [What the study found](#what-the-study-found) |
| CP | Context parroting, the forecast that copies the past. | [Names in the code](#names-in-the-code) |
| LPC | Local predictability condition: a property of one moment that affects how well we can forecast from it. | [The idea](#the-idea) |
| LT | Lyapunov time: the time in which a small error grows by a factor of about 2.7, on average. 1 LT = 30 steps. | [Names in the code](#names-in-the-code) |
| phase J | The second confirmatory result, about which conditions carry information. | [What the study found](#what-the-study-found) |
| PLP | Latent-state propagation, the forecast that solves the equations. | [Names in the code](#names-in-the-code) |

## Glossary of symbols

| Symbol | Meaning | Units | First use |
|---|---|---|---|
| *w* | Weight on CP in the mix of the two forecasts, from 0 to 1 | 1 | [Names in the code](#names-in-the-code) |
