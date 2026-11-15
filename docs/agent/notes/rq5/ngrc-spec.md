# NG-RC specification (RQ5 note). Retrieved 2026-11-15

Sources read:
- [G] Gauthier, Bollt, Griffith, Barbosa, "Next Generation Reservoir Computing", Nat. Commun. 12, 5564 (2021), doi 10.1038/s41467-021-25801-2. The journal page was behind a redirect. I read the **arXiv preprint dated July 21, 2021 (arXiv:2106.07688)**, not the journal text. Numbers and equation numbers below are the preprint's. Status of journal-version equivalence: unconfirmed.
- [R] Ratas & Pyragas, Phys. Rev. E 109, 064215 (2024), doi 10.1103/PhysRevE.109.064215. Read the full open-access PDF (https://ndlab.lt/publications/PhysRevE.109.064215.pdf), pp. 1-8 of 11. The Appendix (bifurcation parameter) and references were not read.

## 1. Features
- [G] Eq. 5: O_lin,i = X_i ⊕ X_{i-s} ⊕ ... ⊕ X_{i-(k-1)s}, with d·k components. "(s-1) is the number of skipped steps". Warm-up is only s·k steps.
- [G] Eq. 6: O_nonlin^(p) = O_lin [⊗] ... [⊗] O_lin (p times). "[⊗] collects the unique monomials", so the quadratic part has (dk)(dk+1)/2 terms.
- [G] Eq. 9, Lorenz63: O_total = c ⊕ O_lin ⊕ O^(2)_nonlin, with 1 + dk + dk(dk+1)/2 components. With d=3 and k=2 that is 28. Eq. 10, double-scroll: O_lin ⊕ O^(3) with no constant, 62 features, because of odd symmetry.
- [R] Eqs. 5-11: R_i = [R_i, R_{i-nτ}, ..., R_{i-(k-1)nτ}]^T (scalar, delay τ = nτ·Δt). O = 1 ⊕ O^(1) ⊕ ... ⊕ O^(m), where O^(l) holds all unique monomials of degree l. Length d_l = Π_{i=0}^{l-1}(k+i)/l!, and d = 1 + Σ d_l. The constant is c = 1 ("without loss of generality").
- [R] Eq. 2: the series is rescaled to [-1, 1], R = 2(S - S_mn)/(S_mx - S_mn) - 1. S_mx and S_mn come from the training data.
- [R] NG-RC-Ch variant, Eq. 19: monomials are replaced by products of Chebyshev polynomials of the first kind, T_j1(R_i)T_j2(R_{i-nτ})... The gain over monomials is large only at high degree.

## 2. Regression and target
- [G] Eq. 3: W = Y_d O^T (O O^T + αI)^-1 (Tikhonov). Eq. 11: Y_{i+1} = Y_i + W O_{i+1}. Quote: "the NG-RC learns the difference between the current and future step" (increment target, Euler-like).
- [R] Eq. 6: R_{i+1} = R_i + Δt·W O(R_i). Eq. 12: target Y_i = (R_{i+1} - R_i)/Δt. Eq. 16: W = Y O^T (O O^T + βI)^-1. So the target is the **increment divided by Δt**, which differs from [G] by a factor Δt in the scale of W (and hence of β).
- Regression matrix: Eq. 14 stacks feature columns O_i; Eq. 13 stacks targets. Both have n-(k-1)nτ-1 columns.

## 3. Autonomous loop
- [G]: "listening" phase, then "the components of X(t) are no longer provided ... the predicted output is fed back to the input". The feature vector comes from the model's own outputs.
- [R] Eq. 17: R̂_{i+1} = R̂_i + Δt W O(R̂_i) for i ≥ n. Initial conditions R̂_i = R_i for the last (k-1)nτ steps (warm-up window t_w = (k-1)τ). For continuous prediction, the loop is re-seeded from the true data every Δt, and the prediction T_pred is read off. When |R̂| > 1, R̂ = sgn(R̂) is applied before RMSE (a clipping event; count it per PRIME.4).
- [R] Valid prediction time: first time |R̂ - R|/2 > ε_th = 0.01 (Eq. 4). RMSE normalised by σ_R (Eq. 3).

## 4. Hyperparameters and values reported
| Source | System | Δt | k, s or τ | order | β/α | train |
|---|---|---|---|---|---|---|
| [G] Fig 2 | Lorenz63, full state | 0.025 | k=2, s=1 | p=2 + const | α=2.5e-6 | 400 points (10 time units); forecast to ~5 Lyapunov times; Lyapunov time 1.1 |
| [G] Fig 4 | Lorenz63, infer z | 0.05 | k=4, s=5 | 45 features | α=0.05 | 400 points |
| [G] Fig 3 | double-scroll | 0.25 | k=2, s=1 | p=3 | not read | 400 points (T=100) |
| [R] Table I | Rössler y | - | k=3, τ=1.5 (FNN + mutual information) | - | - | - |
| [R] Table I | Lorenz x | - | k=3, τ=0.15 | - | - | - |
| [R] Table I | electronic Rössler-like v2 | 33.3 µs | k=4, τ=7Δt | - | - | - |
| [R] Fig 1 | Rössler | 0.1 | k=3, τ=1.5 | m=8 | Ch 1e-7, Mn 1e-3 | T_train=1000 |
| [R] Fig 2 | Rössler | 0.05-0.5 | same | m=8, 14 | grid 1e-3..1e-9, chosen per Δt to maximise median T_vp | 2000 |
| [R] Fig 5 | Lorenz | 0.005 | k=3, τ=1.5 [as printed] | m=9 | 1e-9 | 100 |
| [R] Fig 6 | Lorenz | 0.001-0.15 | k=3, τ=0.15 | m=9, 21 | as above | 200 |
| [R] Fig 9 | experiment | 33.3 µs | k=4, τ=7Δt | m=9 (Ch) | 1e-9 | 15000Δt |

The Fig 5 caption prints τ = 1.5 for Lorenz; this conflicts with Table I (0.15). I report it as printed and flag it as a likely typo (unconfirmed).

- [R] Results: Rössler with m=14 reaches valid prediction of about 13 Lyapunov times with Chebyshev features (Fig. 2) against about 10 for monomials. In Lorenz, monomials with m=21 reach 1.5-1.9 Lyapunov times and Chebyshev features reach 2.7-3.3. The abstract states: "prediction is only effective if the feature vector ... contains monomials of a sufficiently high degree".
- [R] Lorenz x: only odd-degree terms are used (symmetry known in advance), and S_mx = -S_mn. For z (no symmetry) both even and odd degrees are used.
- Model size: for k=3 and m=14, d = 1 + Σ C(k+l-1, l) = C(k+m, m) = 680 (my arithmetic from Eq. 11, not quoted).

## 5. Partial observation in [R]
Yes, it uses Takens-type delay vectors. Quote (Sec. II): "We estimate the embedding dimension k using the false nearest-neighbors algorithm [51] and evaluate the embedding delay time τ from the first minimum of average mutual information [52]." The feature vector uses only the k delayed scalars. In the Δt→0 limit, the model becomes a scalar delay differential equation (Eq. 18). Only one scalar is observed: Rössler y, Lorenz x or z, and circuit v2.

## 6. Noise
- [G]: "Our study only considers data generated by noise-free numerical simulations." A noise-driven Lorenz case is in the Supplementary Information ("NG-RC learns the equivalent noise-free system as long as α is increased"). I did not read that SI section, so the details are unconfirmed.
- [R]: no controlled noise sweep. Noise enters only via the experimental circuit data (Fig. 9). The authors attribute the less scattered return map to "the ability of the next-generation RC algorithm to filter out noise" (a qualitative claim, not tested).

## 7. Rössler / Chua
- Rössler: standard (a=b=0.2, c=5.7; Λ=0.071, Lyapunov time 14.08). Lyapunov exponent from the trained model Λ=0.060 against 0.062 for the data (about 3%). A bifurcation diagram was reconstructed (Fig 4; k=4, m=7, β=1e-3).
- Chua: **none** in either paper. The circuit in [R] is a Rössler-like oscillator [R ref. 49]. [G] has a double-scroll circuit (Eq. 8, R1=1.2, R2=3.44, R4=0.193, α=11.6, Ir=2.25e-5; Lyapunov time 7.81), which is a different system from Chua's, but Chua-like.

## Caveats for implementation
- Scale convention: [G] has no Δt factor in the update, [R] has Δt. β is therefore not transferable between them.
- Values reported are per-system, tuned by trial and error ([R] Fig. 1 text) or by a grid over β. I did not find a general rule.

## Addendum: open questions
Retrieved 2026-11-15. Status words: confirmed / unconfirmed (secondary) / not found.

**(1) NG-RC benchmark values on Lorenz-63.**
- Only the values in section 4 are available: [G] Fig 2, 400 training points (10 time units), Δt=0.025, forecast to about 5 Lyapunov times (Lyapunov time 1.1). Status: carried from the earlier read of the arXiv preprint. No NMSE number is recorded in this note.
- I could not obtain the preprint text again. arxiv.org/pdf/2106.07688 returned an unreadable compressed PDF, and the abs page only says: "requires even shorter training data sets and training time" (abstract). So an NMSE or horizon table for [G] is **not found**. Do not use an NMSE value from memory.
- Noise in [G]: only the SI case (section 6), details unread. Not found.
- Later literature (search snippets only, full texts and numbers not read, all unconfirmed):
  - Chepuri et al., "Hybridizing Traditional and Next-Generation Reservoir Computing...", arXiv:2403.18953. Search summary: the supplement reports valid prediction time for Lorenz against time step and input noise level.
  - Sherkhon et al., "Adaptive Nonlinear Vector Autoregression: Robust Forecasting for Noisy Chaotic Time Series", arXiv:2507.08738. Search summary: the authors state that no earlier studies ran NG-RC experiments on noisy data, and test Lorenz-63 with synthetic noise.
  - Cestnik & Martens, arXiv:2509.11338. Search summary: small measurement noise during training acts as a regularizer and improves autonomous stability.
- Next step if wanted: fetch the HTML (not PDF) of 2403.18953 and 2507.08738 for the noise tables.

**(2) 4-D hyperchaotic Rössler (Rössler 1979, Phys. Lett. A 71, 155-157, doi 10.1016/0375-9601(79)90150-6).**
- Equations confirmed (Wikipedia, "Hyperchaos"): "x˙=−y−z, y˙=x+0.25y+w, z˙=3+xz, w˙=−0.5z+0.05w." The page gives no exponents. I did not read the 1979 paper itself.
- Exponents: **unconfirmed (secondary)**. A search-tool summary of Scholarpedia "Hyperchaos" (http://www.scholarpedia.org/article/Hyperchaos) gave λ1=0.112, λ2=0.019, λ3=0, λ4=−25.188, with initial condition (−10, −6, 0, 10). The Scholarpedia page itself failed to load (expired certificate), so I did not see the passage, the integrator or the step. Time unit: per unit time.
- Kaplan-Yorke dimension: **not found in any source**. My arithmetic from the unconfirmed exponents: partial sums 0.112, 0.131, 0.131, so j=3 and D_KY = 3 + 0.131/25.188 ≈ 3.005. This is computed, not quoted.
- Implication for the 7-D embedding: with D≈3.005, 2D+1 ≈ 7.01. A Takens-type sufficient bound (embedding dimension > 2·D_box) would give 8, not 7. So 7 is defensible as a practical choice but is not guaranteed by the bound. Box-counting dimension, not Lyapunov dimension, is what Takens uses.
- Lyapunov time from λ1=0.112: about 8.9 time units (my arithmetic, unconfirmed).
- Not usable: a spectrum (0.0750, 0.0366, 0, −1.6617), D_KY 3.0672 appeared in a search summary of a Li-Sprott-Thio paper, for a different parameter set.
- Recommendation: compute λ and D_KY directly (Benettin, stated integrator and step) for the study's own parameters before citing any number.
- Note: a search tool echoed back exponent values I had put in a query. I discarded those. Only the Scholarpedia-attributed values above came from a result that was independent of my query.
