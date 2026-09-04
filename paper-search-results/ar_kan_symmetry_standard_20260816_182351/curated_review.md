# Autoregressive KANs, structured KANs, and physics: a structure-first literature map

Search date: 2026-08-16
Scope: KAN architectures that are autoregressive, causal, recurrent, periodic/frequency-aware, symmetry-preserving, or used in physics. Official author code is preferred and explicitly distinguished from papers without located code.

## Bottom line

The exact intersection requested is still open. I found KAN models that are autoregressive in a forecasting or causal-token sense, and KAN models that impose periodic or group-symmetry structure, but I did **not** find an open-source paper that combines all three properties in one demonstrated model:

1. a normalized autoregressive factorization,
2. KAN conditional maps, and
3. an exact periodic, parity, gauge, quantum-number, or nontrivial group constraint.

The paper named **AR-KAN** is important but narrower than its name may suggest: it freezes coefficients from a classical AR model and uses them to reweight a lag vector before a static KAN. It is not a recurrent KAN and not a normalized autoregressive generator. The most relevant transferable symmetry mechanisms therefore come from two adjacent literatures: exact-symmetry KAN layers and symmetry-aware autoregressive neural quantum states.

## What “autoregressive” means in this literature

| Meaning | Mathematical/structural test | Examples | Can directly and independently sample a normalized many-body distribution? |
|---|---|---|---|
| Classical lag autoregression | A prediction uses fitted lag coefficients, e.g. `xhat[t+1] = sum_i a_i x[t-i]` | AR-KAN | No |
| Causal recurrent sequence model | Hidden state updates from `x_t` and `h_{t-1}` | TKAN, seqKAN | Not by itself |
| Causal token/patch model | Masked next-token or next-patch loss and iterative decoding | KAN language models, KANformer | Yes for the modeled token distribution if conditionals are normalized |
| Normalized autoregressive density/wavefunction | `p(x)=prod_i p(x_i | x_<i)` with prefix-only logits and ancestral sampling | AR neural quantum states | Yes |

This distinction matters: calling a forecaster “AR” does not establish exact normalization, unbiased ancestral sampling, or compatibility with prefix-level symmetry masks.

## 1. Direct and near-direct autoregressive KAN work

### AR-KAN: autoregressive weights before a static KAN

**Sources:** [paper](https://arxiv.org/abs/2509.02967), [official code](https://github.com/ChenZeng001/AR-KAN)

The architecture has two stages:

1. fit an `AR(p)` model, typically via Yule–Walker, to obtain lag coefficients `a_i`;
2. freeze those coefficients as lag filters/elementwise weights and feed the reweighted delay vector to an ordinary feed-forward KAN.

In shorthand,

`[x_t, ..., x_{t-p+1}] -> [a_1 x_t, ..., a_p x_{t-p+1}] -> KAN -> xhat_{t+1}`.

The AR front end supplies temporal/spectral bias for almost-periodic signals with possibly incommensurate frequencies; the KAN supplies a nonlinear static map. This is the clearest paper using the exact name AR-KAN, but periodicity is **encouraged**, not guaranteed. The released code is official and MIT-licensed, primarily as notebooks.

### TKAN: recurrent KAN substates inside a modified LSTM

**Sources:** [paper](https://arxiv.org/abs/2405.07344), [official code](https://github.com/remigenet/TKAN), [package](https://pypi.org/project/tkan/)

Each recurring KAN branch forms a substate from the current input and its previous substate, applies a KAN map, and updates its recurrence. A simplified representation is

`s_l,t = W_l,x x_t + W_l,h htilde_l,t-1`,
`otilde_l,t = phi_l(s_l,t)`,
`htilde_l,t = W_hh htilde_l,t-1 + W_hz otilde_l,t`.

Outputs from several branches are concatenated into `r_t`; a modified LSTM uses `r_t` to form its output gate while retaining its forget, input, and cell-memory machinery. TKAN is causal and recurrent, but its paper does not define a normalized autoregressive density and it does not hard-code periodicity or symmetry.

### seqKAN: a more purely KAN recurrence

**Sources:** [paper](https://arxiv.org/abs/2502.14681), [official code](https://github.com/data-eng/seqKAN), [archived release](https://doi.org/10.5281/zenodo.14899652)

seqKAN removes the conventional MLP/LSTM-style learned scalar matrices and fixed activations from the recurrence. One KAN maps the current input and previous hidden value to the new hidden value, while a second KAN maps the new hidden value and previous raw input to the output:

`h_t = Phi_h([x_t, h_t-1])`,
`y_t = Phi_o([h_t, x_t-1])`.

The published pendulum experiment uses a narrow hidden state; previous raw inputs are hard-wired into the output map after a wider-hidden alternative performed poorly. This makes learned dynamics inspectable through edge splines. It is a causal sequence model, not yet an autoregressive probability model.

### KANformer: autoregressive patch forecasting

**Sources:** [journal paper PDF](https://jase.tku.edu.tw/jase/wp-content/uploads/2026/03/043_2025_1008_V31.pdf), [DOI](https://doi.org/10.6180/jase.202608_31.043)

KANformer splits a load series into non-overlapping patches, normalizes and embeds them, and replaces the Transformer feed-forward MLP with a spline KAN block. It then trains and decodes patches autoregressively and adds iterative residual refinement. This is a genuine causal patch-generation structure, but no periodic or symmetry constraint is built into the KAN layer. I did not locate an author-linked public repository.

### KAN feed-forward layers in causal language models

**Sources:** [paper](https://arxiv.org/abs/2607.15525), [official reproduction code](https://github.com/ACS-USP/kan-lm-study), [checkpoints](https://huggingface.co/ACS-USP/kan-lm-study-checkpoints)

This study replaces causal-Transformer feed-forward blocks with B-spline, grouped-Chebyshev, rational GR-KAN, and related KAN variants. The autoregressive factorization comes from the causal Transformer mask; the KAN changes the token-wise nonlinear map. The experiments are a useful negative result: scalar-edge functions can be audited and pruned, but the tested KAN replacements do not show a consistent quality or latency advantage over strong MLP/SwiGLU baselines. [KAN-GPT](https://github.com/AdityaNG/kan-gpt) is also useful implementation-only code, but is not evidence from a peer-reviewed paper.

### KaCGM: KAN structural equations with ancestral DAG sampling

**Sources:** [paper](https://arxiv.org/abs/2603.20184), [official code](https://github.com/aalmodovares/kacgm)

KaCGM parameterizes each known-DAG structural equation or conditional mechanism with a KAN. Continuous variables use additive-noise mechanisms; categorical variables use KAN-produced probabilities. It supports ancestral observational, interventional, and counterfactual sampling. This is an autoregressive-like factorization over a causal DAG, not a time-ordered sequence model, and no special symmetry is imposed.

## 2. How KANs are modified to learn periodic or multiscale structure

These models provide **inductive bias**, not exact physical symmetry, unless stated otherwise.

| Work | Structural change | Learned property | AR status | Code |
|---|---|---|---|---|
| [SineKAN](https://arxiv.org/abs/2407.04149) | Replace B-spline edge functions by sums of learnable sine terms on a structured phase grid | Periodic scalar maps; frequency extrapolation bias | Feed-forward | [Official](https://github.com/ereinha/SineKAN) |
| [TimeKAN](https://arxiv.org/abs/2502.06910) | Cascaded moving-average/frequency decomposition; each band gets a depthwise-convolution plus Chebyshev-KAN branch, with order increasing toward high frequencies | Multi-frequency dynamics | Direct multi-horizon, non-AR | [Official](https://github.com/huangst21/TimeKAN) |
| [TFKAN](https://arxiv.org/abs/2506.12696) | Separate time and Fourier-domain KAN branches; selectively expand the frequency branch and mix domains | Global periodicity plus local temporal variation | Direct forecasting, non-AR | [Official](https://github.com/LcWave/TFKAN) |
| [KAN4TSF/RMoK v1](https://arxiv.org/abs/2408.11306v1) | RevIN followed by sparse top-k routing among heterogeneous KAN experts per variable | Different bases specialize to different temporal patterns; daily peaks are diagnosed after training | Direct forecasting, non-AR | [Official repo, now EasyTSF](https://github.com/2448845600/EasyTSF) |
| [Wav-KAN](https://arxiv.org/abs/2405.12832) | Replace each spline edge with a translated/scaled mother wavelet | Localized multiresolution and high/low-frequency features | Feed-forward | [Official](https://github.com/zavareh1/Wav-KAN) |

SineKAN’s edge map can be written schematically as

`y_i = sum_j sum_k A_i,j,k sin(omega_k x_j + phi_j,k) + b_i`.

Learned amplitudes and frequencies make scalar edges well suited to periodic functions. This is not the same as translation invariance of a lattice configuration: a network may use periodic basis functions while still assigning different outputs to two configurations related by a lattice translation.

TFKAN makes a related distinction explicit. Its frequency branch can learn sparse Fourier content and handle the conjugate structure required for real signals, but Fourier conjugacy is a signal representation property—not a general group symmetry of the target physics.

## 3. How KANs impose parity or other exact symmetries

| Work | Exact mechanism | Symmetry type | AR status | Code |
|---|---|---|---|---|
| [Reflection-symmetric SineKAN NQS](https://arxiv.org/abs/2506.01891) | Shared network evaluated on a configuration and its center reflection: `Psi(σ)=S(σ)+S(Rσ)` | Exact center-reflection invariance | **Non-AR**; local Metropolis–Hastings | [Official](https://github.com/ereinha/SineKAN_NQS) |
| [EKAN](https://arxiv.org/abs/2410.00435) | Spline/SiLU basis functions gate representation channels; equivariant linear weights are constrained by matrix-group representations; a lift layer aligns raw and representation spaces | Arbitrary matrix-group equivariance | Non-AR | [Official](https://github.com/hulx2002/EKAN) |
| [FS-KAN](https://arxiv.org/abs/2509.24472) | Tie whole univariate edge functions along group orbits: `phi_q,p = phi_sigma(q),sigma(p)` | Exact permutation-subgroup equivariance/invariance | Non-AR | No author-linked public code located |
| [BiKAN](https://arxiv.org/abs/2608.01490) | Circular rolls create degree-2 Walsh characters; learned binary projections and XNOR-popcount operations mix them | Binary/XOR parity on `{-1,+1}` variables | Non-AR | [Official](https://github.com/OSU-STARLAB/BiKAN) |

Two terminology warnings are essential:

- **Reflection parity** means transformation under a spatial reflection or inversion, e.g. `Psi(Rσ)=+Psi(σ)` or `-Psi(σ)`.
- **Walsh/XOR parity** means products/XORs of binary variables. BiKAN targets the latter; it is not automatically a spatial-parity model.

Likewise, rSineKAN’s sum over `σ` and its reflected image guarantees an even reflection sector, but is performed on a whole configuration. It does not preserve autoregressive conditionals. Full translation averaging would also multiply inference cost by the orbit size unless a more efficient equivariant construction is used.

## 4. KANs used in physics

### Neural quantum states

The most direct KAN-NQS paper is [Probing Quantum Spin Systems with Kolmogorov-Arnold Neural Network Quantum States](https://arxiv.org/abs/2506.01891), with [official code](https://github.com/ereinha/SineKAN_NQS). The SineKAN receives the **whole** spin configuration and outputs the wavefunction value; samples are generated by local Metropolis–Hastings. The paper’s RNN-LSTM baseline, not its SineKAN, uses direct autoregressive sampling. The models cover the transverse-field Ising, anisotropic Heisenberg, and `J1-J2` spin chains, with additional two-dimensional tests.

This makes it excellent evidence that sinusoidal KAN edges and reflection symmetrization are useful NQS ingredients, but it is not evidence for an autoregressive KAN wavefunction.

### Equivariant interatomic potentials

[Kolmogorov-Arnold Networks for Materials: A Study on Equivariant Atomistic Models](https://arxiv.org/abs/2409.03430) tests KAN substitutions in Allegro, NequIP, MACE, and ETGNN. Its strongest engineering lesson is selective replacement: preserve the host model’s `E(3)`-equivariant geometric backbone and put the KAN in a compatible output/readout block, rather than replacing every MLP. The released [MACE-KAN code](https://github.com/Hongyu-yu/mace-kan) implements this output-block route.

### Scientific discovery and physics-informed KANs

[KAN 2.0](https://arxiv.org/abs/2408.10205), published as [Kolmogorov-Arnold Networks Meet Science](https://journals.aps.org/prx/abstract/10.1103/4t7t-v19l), extends the original KAN framework toward symbolic extraction of formulas, conservation laws, Lagrangians, constitutive relations, and symmetries; the main implementation is [pykan](https://github.com/KindXiaoming/pykan). A large adjacent literature uses KAN bases in physics-informed neural networks for PDEs. Those works are relevant for boundary conditions and spectral bias, but they generally solve fields globally and are not autoregressive models.

## 5. Non-KAN autoregressive symmetry mechanisms that transfer cleanly

These are the closest blueprints for constructing a true symmetry-aware AR-KAN.

### Gauge/anyon constraints by prefix masking and renormalization

**Source:** [Gauge Invariant and Anyonic Symmetric Transformer and RNN Quantum States](https://arxiv.org/abs/2101.07243)

A standard autoregressive block first produces the conditional distribution for the next composite particle. A gauge block then sets to zero the choices that violate constraints on the already completed prefix and renormalizes the remaining choices. Because masking happens inside every normalized conditional, both evaluation and ancestral sampling remain exact. This is not equivalent to generating from an unconstrained model and projecting invalid full configurations afterward. No author-linked public implementation was located in this search.

### Multiple diagonal quantum numbers by feasible-prefix pruning

**Sources:** [Autoregressive Neural Quantum States with Quantum Number Symmetries](https://arxiv.org/abs/2310.04166), [official supporting code](https://github.com/Exferro/anqs_quantum_chemistry)

The sampler tracks a vector of partial symmetry eigenvalues and uses a memoized sampling-tree viability test to decide whether each candidate next occupation can still be completed into all requested sectors. The paper distinguishes three algorithms. **MU** (Mask-Unphysical) zeros infeasible next branches and makes the sole remaining branch probability one; used consistently in evaluation and sampling, it defines a normalized constrained ansatz with rejection-free ancestral sampling. **DU** (Discard-Unphysical) leaves the original conditionals intact and discards samples entering dead branches, so the returned batch can shrink and is not the same normalized sector-conditioned ansatz. **MU-d** switches from MU to DU for its final levels and inherits that final attrition. The code implements particle-number/U(1) and `Z2`-type symmetries, masking invalid logits before conditional renormalization.

### Open-source AR-RNN NQS with U(1) and parity examples

**Sources:** [paper](https://doi.org/10.1103/PhysRevResearch.2.023358), [official code](https://github.com/mhibatallah/RNNWavefunctions)

RNNWavefunctions implements normalized recurrent conditionals and contains working examples for zero-magnetization `U(1)` constraints, parity symmetrization, two-dimensional recurrent states, periodic boundary conditions, and frustrated-spin models. It is not a KAN, but it is the most immediately reusable open-source testbed in this set for checking whether a proposed KAN recurrence preserves causal sampling and a physical-sector constraint.

Its `U(1)` implementation is the clean transferable part: once either symbol count reaches `N/2`, the invalid next-symbol amplitude is set to zero and the two amplitudes are renormalized; both sampling and log-amplitude evaluation use the same rule, so exact `S_z=0` ancestral sampling is preserved. Its “parity” example is different: it averages the probability of a configuration and its reversed configuration during evaluation, but the supplied `sample()` still draws from the unsymmetrized base RNN. Reflection-invariant normalization is mathematically preserved by the orbit average, but that particular code does not directly sample the symmetrized distribution.

## 6. Design implication: what a defensible symmetry-aware AR-KAN should look like

A minimal normalized construction is

`prefix x_<i -> causal TKAN/seqKAN/causal-Transformer state -> KAN conditional logits -> feasibility mask -> renormalize -> sample x_i`.

The responsibilities should remain separate:

1. **Causal backbone:** no information from `x_i` or future variables may enter the state that produces the `i`th conditional.
2. **KAN conditional head:** spline, sine, Fourier, wavelet, or shared-edge functions model nonlinear conditional structure.
3. **Exact constraint layer:** prefix-feasibility masks enforce `U(1)`, particle number, gauge constraints, or other diagonal sectors before renormalization.
4. **Group symmetry:** use orbit-shared functions/equivariant representations only where the group action is compatible with the chosen causal ordering; otherwise symmetrize the full wavefunction and accept that this is a different, generally non-AR construction.

Naively averaging next-site conditionals over reflections or translations is unsafe: the transformed configuration may change the prefix/future partition, so the averaged objects need not define the intended normalized joint distribution. The safe options are a group-compatible ordering/canonicalization, a proof that function sharing preserves every conditional, or an explicit whole-wavefunction symmetrization with a non-autoregressive sampler.

## 7. Recommended reading order

1. **AR structure:** AR-KAN -> TKAN -> seqKAN -> the KAN language-model study.
2. **Periodicity:** SineKAN -> TimeKAN/TFKAN -> Wav-KAN.
3. **Exact symmetry:** rSineKAN NQS -> EKAN -> FS-KAN.
4. **Physics and normalization:** gauge-invariant AR-NQS -> quantum-number AR-NQS -> RNNWavefunctions.
5. **Selective physics integration:** equivariant atomistic KANs -> KAN 2.0.

## Search and evidence notes

The reproducible broad search queried OpenAlex and arXiv with three concept blocks: direct autoregressive/sequential KANs, periodic/symmetry-modified KANs, and physics/quantum KANs. It deduplicated 176 retrieved records to 174 unique records and screened all 174; 58 received an RCS of at least 5 and 17 received an RCS of at least 7. The standard-tier budget was 180 records, so screening stopped at 174 (above the 80% budget stop threshold).

The discovery-curve fit failed, so its numerical coverage estimate should not be treated as a reliable saturation claim. Exact-title and repository checks were therefore used to recover and verify the small direct-AR set and official code links. “No code located” means no credible author-linked public repository was found, not that code cannot exist.
