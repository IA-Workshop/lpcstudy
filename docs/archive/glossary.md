# Glossary of the archive

<!-- techlint: ste flavored -->

All guides in this folder share these two tables. The [results guide](../results_guide.md#glossary-of-terms) has its own glossary for the results.

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| AI | Artificial intelligence: here, the language models that wrote code and notes as agents. | [Archive](README.md) |
| AMI | Average mutual information: a measure of how much one value of a series tells about a later value. | [Settings](technical-lessons.md#choosing-the-settings-of-the-method) |
| band | The range of values of a statistic that supports a hypothesis. | [Decisions](decisions-and-defects.md#the-decisions-that-matter-most) |
| blast radius | The set of tests that a change can affect. | [Tests](how-we-worked.md#rules-for-tests) |
| chaotic system | A system with exact rules in which almost equal starts soon lead to very different futures. | [History](study-history.md#the-question) |
| commitment | A published digest of a secret seed. It shows later that the seed did not change. | [Freeze](how-we-worked.md#sealed-seeds-and-the-freeze) |
| confidence interval | A range from a method that contains the true value in a stated share of repeated studies. | [Decisions](decisions-and-defects.md#the-decisions-that-matter-most) |
| CONF-n | A sealed seed. CONF-1 belongs to the first study, and CONF-5 to CONF-9 belong to phase J. | [History](study-history.md#two-kinds-of-evidence) |
| CP | Context parroting, the analog forecaster: it finds the most similar past moment and copies what followed. | [History](study-history.md#the-question) |
| CPU | Central processing unit: the general processor of a computer. | [Rehearsal](study-history.md#phase-d-rehearsal) |
| CSQ | Consequence class: how much harm an error in the work can do. CSQ2 work is relied on by others, CSQ3 work only by the team. | [Codes](how-we-worked.md#the-documents-of-the-rules) |
| DEC-n | A recorded decision. | [Register of decisions](decisions-and-defects.md#register-of-decisions) |
| DEF-n | A recorded defect. | [Register of defects](decisions-and-defects.md#register-of-defects) |
| development seed | A registered random seed (DEV-n) for exploration. A result on it is not a test of a hypothesis. | [History](study-history.md#two-kinds-of-evidence) |
| DEV-n | See development seed. | [History](study-history.md#two-kinds-of-evidence) |
| digest | A short code calculated from a file. It changes when any byte of the file changes. Also called hash. | [Archive](README.md#how-to-find-a-file-from-an-old-path) |
| Dysts | A published collection of chaotic systems with their equations and reference values. | [More systems](study-history.md#phase-h-more-systems) |
| finite difference | The change of a function over a small step, divided by the step: an estimate of the derivative. | [Integration](technical-lessons.md#integrating-the-equations) |
| freeze | To record the exact design, code and settings before a sealed run. | [Freeze](how-we-worked.md#sealed-seeds-and-the-freeze) |
| GPU | Graphics processing unit: a processor for many calculations at the same time. | [Rehearsal](study-history.md#phase-d-rehearsal) |
| H2a, H2b | Hypotheses of the design, version 3. H2a: the growth rate of errors is not needed for the weight. H2b: the weight responds to noise and to library size. | [Decisions](decisions-and-defects.md#the-decisions-that-matter-most) |
| incident | A defect that reached a published result. | [Defects](decisions-and-defects.md#register-of-defects) |
| ledger | The append-only list of the owner's approvals and rulings. Each entry contains the digest of the entry before it. | [Phases](study-history.md#the-phases) |
| JAX | A Python library for fast numerical calculation on a CPU or a GPU. | [File index](file-index.md#numerical-methods-and-checks) |
| LM | Levenberg–Marquardt: a step-by-step search for the values that fit data best in the least-squares sense. | [Estimator](technical-lessons.md#the-state-estimator-can-settle-on-a-wrong-answer) |
| local minimum | A point where a search stops because each small step makes the fit worse, although a better point exists elsewhere. | [Estimator](technical-lessons.md#the-state-estimator-can-settle-on-a-wrong-answer) |
| local predictability conditions | Four measurable properties of a state: recurrence (R), observability (O), instability (I) and noise sensitivity (N). | [History](study-history.md#the-question) |
| log-rank test | A statistical test that compares how long two groups survive. | [Statistics](technical-lessons.md#statistics-of-a-chaotic-series) |
| LPC | Local predictability conditions. | [Archive](README.md) |
| LT | Lyapunov time: the time in which a small error grows by a factor of e on average. The study divides it into 30 steps. | [Chaos](technical-lessons.md#measuring-chaos) |
| Lyapunov exponent | The mean rate at which two almost equal states separate. | [Chaos](technical-lessons.md#measuring-chaos) |
| moving-block bootstrap | A method for intervals that draws blocks of consecutive states again and again, so that their dependence stays. | [Statistics](technical-lessons.md#statistics-of-a-chaotic-series) |
| NGRC | Next-generation reservoir computing: a forecaster that fits a polynomial to recent observations. | [RQ5](study-history.md#rq5-the-comparison-campaign) |
| NVVUQ | Numerical verification, validation and uncertainty quantification: the practice of checking a calculation and stating its error. | [Rules](how-we-worked.md#the-documents-of-the-rules) |
| owner | The person who is responsible for the study and takes the final decisions. | [Phases](study-history.md#the-phases) |
| PLP | Physics-based latent-state propagation: the forecaster that estimates the hidden state and integrates the known equations. | [History](study-history.md#the-question) |
| preset | A named set of sizes for a run: smoke (smallest), pilot, or full. | [Register of decisions](decisions-and-defects.md#register-of-decisions) |
| promoted | Recorded in the ledger by the owner as an official result. | [Phases](study-history.md#the-phases) |
| provenance | The record of how an output was made: seed, code version, environment and device. | [Phase B](study-history.md#phase-b-code-changes) |
| Q-N | The estimate of how much noise sensitivity adds to the other three conditions. | [Register of decisions](decisions-and-defects.md#register-of-decisions) |
| regime | A group of states with similar conditions that share one weight. | [Register of decisions](decisions-and-defects.md#register-of-decisions) |
| RK4 | Fourth-order Runge–Kutta: a common method to integrate differential equations step by step. | [Integration](technical-lessons.md#integrating-the-equations) |
| RQ5 | The fifth research question: a development campaign that compares the hybrid with other methods. | [RQ5](study-history.md#rq5-the-comparison-campaign) |
| S1 to S6 | The six extension systems of phase H. | [More systems](study-history.md#phase-h-more-systems) |
| sealed seed | A random seed (CONF-n) that the owner draws after the freeze and that nobody has used before. | [History](study-history.md#two-kinds-of-evidence) |
| T0 to T3, TD | Levels of agreement for the comparison of two runs, from identical to the last bit (T0) to statistical (TD). | [Comparison](how-we-worked.md#how-two-runs-were-compared) |
| unit of work | One task with its own plan and acceptance criteria, named WU-n. | [Cycle](how-we-worked.md#the-old-cycle-of-a-change) |
| V1 to V7 | The validation checks of each run. V1: derivatives. V2: accuracy of the least-squares fit. V3: length of the CP forecast (report only). V4: number of noise draws. V5: survival curve. V6: integration step. V7: efficiency of the state estimator. | [More systems](study-history.md#phase-h-more-systems) |
| validation gate | The set of validation checks that each run must pass: all except V3. | [More systems](study-history.md#phase-h-more-systems) |
| WU-n | See unit of work. | [Cycle](how-we-worked.md#the-old-cycle-of-a-change) |

## Glossary of symbols

| Symbol | Meaning | Units | First use |
|---|---|---|---|
| a, b | Fitted coefficients of the CP starting error in rule A4 | 1 | [A4](technical-lessons.md#which-coefficients-of-the-closed-formula-matter) |
| a′, b′ | Fitted coefficients of the PLP starting error in rule A4 | 1 | [A4](technical-lessons.md#which-coefficients-of-the-closed-formula-matter) |
| w | Weight on the CP forecast in the blend, from 0 to 1 | 1 | [Blend](technical-lessons.md#the-mathematics-behind-the-blend) |
| λ | Largest Lyapunov exponent | 1/time unit of the system | [Chaos](technical-lessons.md#measuring-chaos) |
