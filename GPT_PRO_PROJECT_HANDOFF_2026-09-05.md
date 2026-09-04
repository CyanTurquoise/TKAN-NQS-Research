# TKAN / SineGRU / Moss neural-quantum-state project handoff

Snapshot: 2026-09-05 05:15 CST
Workspace: `/path/to/TKAN`
Intended reader: a GPT Pro model with no prior knowledge of this workspace
Audit mode: existing source, protocols, result files, analysis reports, local PDFs, and paper-search exports were inspected. Existing model and result files were not changed, the many model test suites were not re-run, and paper metadata was not refreshed from the web during this handoff audit. A new handoff document is the only intended write.

## 1. What this project is trying to do

The project asks whether Kolmogorov-Arnold Network (KAN), SineKAN, or WavKAN nonlinear maps can improve a two-dimensional autoregressive neural quantum state (AR-NQS) for square-lattice spin systems without losing the strong behavior of the Moss multidimensional recurrent baseline.

The principal physical problems are:

- the periodic `10 x 10` nearest-neighbour antiferromagnetic Heisenberg model (`J1=1`, `J2=0`); and
- the maximally frustrated periodic square `J1-J2` model (`J1=1`, `J2=0.5`).

The wavefunction is autoregressive:

```text
P(s) = product_t P(s_t | s_<t)
log psi(s) = 0.5 log P(s) + i Phi(s)
```

The model samples spin configurations ancestrally, scores them, computes local energies, and trains with variational Monte Carlo (VMC). The core scientific problem is not merely to lower a noisy training row. A correct quantum state must jointly have:

1. broad enough probability support;
2. non-negligible amplitude on Hamiltonian-connected spin-flip configurations;
3. coherent relative phases/signs;
4. a substantially negative off-diagonal energy contribution; and
5. low total energy consistently across independently trained seeds.

## 2. Executive conclusion

The current evidence does **not** support the explanation “KANs are intrinsically unable to model this problem.” It supports a more specific failure chain:

1. Many SineGRU, TKAN, GRU, and Z2 energy curves approach the classical `-0.5` basin, but direct checkpoint evidence of nearly deterministic support exists only for the SineGRU family and selected derivatives that received fresh diagnostics.
2. In those diagnosed SineGRU runs, softmax conditionals become nearly deterministic around a very small set of Néel-like configurations.
3. Hamiltonian-connected configurations then receive tiny amplitude ratios, so the model obtains almost no negative off-diagonal energy.
4. Once on-policy sampling has collapsed, ordinary VMC gradients have little information about configurations that have disappeared from the sampled support.
5. Phase learning is also difficult, but changing the phase head alone cannot repair amplitudes that are already effectively zero.

The strongest direct example is the H64 SineGRU checkpoint:

- fresh energy `-0.499199 +/- 0.000091 E/N`;
- `95.85%` exact-Néel samples;
- only `1%` unique configurations in 2,000 fresh samples;
- off-diagonal energy `-0.000044/site`.

This is a classical-support-collapse state, not a good quantum ground state. By contrast, successful Moss-like checkpoints have essentially no exact-Néel concentration, broad unique support, and off-diagonal energy near `-0.50/site`.

Architecture still matters, but mainly through **placement, state routing, and initialization compatibility**:

- The original one-chain TKAN lacked direct two-dimensional causal routes. Adding upper/vertical context and periodic closure closed most of its one-seed gap to Moss.
- Replacing SineKAN with a parameter-matched MLP did not prevent SineGRU collapse, so the sine basis is not necessary for that failure.
- Replacing SineKAN with Morlet WavKAN inside the same failing SineGRU also did not help.
- Replacing only the **candidate map** of a successful Moss H70 cell with a near-parameter-matched shared WavKAN is the cleanest positive KAN-family placement signal so far.
- Moss factorial tests show discontinuous switching between the quantum and classical basins when candidate, carry, head, reset, and initialization coordinates are recombined. Parameter count alone does not explain the behavior.

The project is therefore at a **mechanism-isolation and multi-seed validation stage**, not at a final-model stage. The planned 3x4 J1-J2 run matrix and its aggregate analysis completed during this audit; the immediate priority is to lock and interpret that evidence, then test a Moss-first candidate-only KAN correction under a controlled, multi-seed protocol.

## 3. Evidence rules the receiving model must follow

### 3.1 Result vocabulary

- `E/N`: energy per lattice site; lower is better.
- `T10` or `last-10`: arithmetic mean of the last 10 training rows. The rows are correlated optimizer states, not independent replicates.
- `fresh evaluation`: new samples drawn from a fixed final checkpoint. Its Monte Carlo standard error describes that checkpoint only; it is not training-seed uncertainty.
- `best row`: the minimum noisy training row. It is useful diagnostically but must not be called the final variational energy.
- `complete`: expected rows, checkpoint, protocol, and result exist and are finite.
- `partial`: some rows/checkpoints exist, but the planned endpoint or final wrapper artifacts do not.
- `implemented/tested`: source-level contract tests exist and a numerical training run exists.
- `implemented/unrun`: source and tests may exist, but there is no production result.
- `proposed`: a design from literature analysis or a note; it is not local evidence.

### 3.2 Statistical boundary

Most comparisons have one independent training seed. In those cases:

- do not run or report a t-test, Wilcoxon test, or seed-level confidence interval;
- do not treat 500 training steps or 2,000 evaluation samples as 500 or 2,000 independent model replicates;
- do not call a one-seed ordering statistically significant or architecture-general;
- call it a finite-budget observation or mechanism screen.

The three-seed results permit means and sample standard deviations, but `n=3` remains too small for a strong population claim. Many arms were selected after broad screening, so winner-selection bias is present.

### 3.3 Physics references

- For the unfrustrated square Heisenberg model, the classical Néel product state gives `E/N=-0.5`. A good quantum state must go below this by learning connected spin flips and the correct relative phase. The local project cites an L10 reference near `-0.67155`.
- At `J2/J1=0.5`, the classical Néel and stripe product states both give `E/N=-0.25`. Local literature notes cite estimates around `-0.498`, but there is no exact local L10 reference in this folder.
- A lower exact-Néel fraction alone is not success. It must be accompanied by more negative off-diagonal and total energies and coherent phases.

## 4. Workspace map and provenance

The outer workspace is not one Git repository. It contains nested repositories, copy-on-write experiment folders, result archives, virtual environments, and literature exports.

| Path | Role | Current status |
|---|---|---|
| `TKAN/OriginalModel` | TKAN sequence-layer source and provenance notes | Live source contains a later batch-layout fix; its README/provenance claim is stale |
| `TKAN/TKAN_NQS` | One-chain TKAN-NQS implementations, 7-option study, Option-05 lineage, EKAN/Z2 studies, and comparisons | Largest experiment archive; many cumulative children and repeated controls |
| `TKAN/SineGRU` | Four-direction Moss-style hidden recurrence with five recurrent SineKAN spin branches | Main diagnosed failure family |
| `TKAN/SineGRUFactorSequence` | Nested factor isolation of affine, candidate KAN, q recurrence, and KAN update routing | Four complete seed-101 arms |
| `TKAN/SineGRUMLP` | Parameter-matched MLP replacement for SineGRU branches | Complete one-seed fresh evaluation |
| `TKAN/WavGRU` | Parameter-matched Morlet replacement for SineGRU branches | Complete one-seed training result |
| `TKAN/MossCarryTKANSequence` | Moss recurrence plus zero-start TKAN memory/KAN-output mechanisms | Four-arm corrected run complete; all arms failed to escape in its unclipped harness |
| `Moss/Square` | Original Moss square-lattice AR-NQS plus isolated GRU, initialization, and WavKAN experiments | Strongest baseline and current J1-J2 work |
| `Moss/Triangular` | Original triangular-lattice AR-NQS code | No structured local production result in this workspace |
| `parityAffect` | Older H128 Moss-derived physical-feature models and coupling-conditioned PINN variants | Smoke/partial transfer evidence plus one PyTorch L8 result |
| `paper-search-results` | Four reproducible paper-search bundles | Search reports exist; coverage fits failed and must not be called exhaustive |
| `KAN_NQS` | Local SineKAN-NQS paper PDF only | Reference material, no local implementation |
| `Fourier_TKAN` | Official AR-KAN time-series notebook repository and PDF | External reference, not an NQS and not the local recurrent TKAN |
| `TKAN/Env`, `Fourier_TKAN/Fourier` | Project-local environments | Exclude from model/source inventories |

Raw filesystem counts at this snapshot, excluding environments, Git internals, and caches:

- 196 `result.json` files;
- 204 `training.csv` files;
- 181 Python test-source files; and
- four paper-search bundles.

These are artifact counts, not model counts. Controls are copied into multiple comparison suites, some runs are superseded, and some result files are invalid or partial.

### Critical provenance inconsistency

`TKAN/OriginalModel/PROVENANCE.md` records SHA-256 `8e82d565...` and calls the source byte-identical to the official release. The live `TKAN/OriginalModel/tkan/tkan.py` now hashes to `91117202...` and contains:

```text
sub_outputs = sub_outputs.stack()
sub_outputs = transpose(sub_outputs, [batch, branch, feature])
aggregated_sub_output = reshape(sub_outputs, [batch, -1])
```

This is the necessary multi-branch batch-layout correction. Therefore:

- treat the live file as a corrected derivative;
- do not call it byte-identical official TKAN;
- treat `OriginalModel/README.md`, `OriginalModel/PROVENANCE.md`, and the corresponding claim in `OneDSnakeTKAN/README.md` as stale;
- the corrected hash is correctly acknowledged by `TKAN/TKAN_NQS/MatchedL6_RNN64_TKAN128_100Steps/README.md`.

Other stale notes:

- `TKAN/SineGRU/README.md` calls the architecture untrained, but later experiment folders contain many completed runs.
- The newest J1-J2 multi-seed README says production had not started, but all 12 endpoints now exist.

## 5. Model structures

### 5.1 Corrected TKAN sequence layer

The TKAN layer is LSTM-inspired, not a standard LSTM and not a GRU. Its recurrent state is:

```text
[h_t, c_t, q_t^(1), ..., q_t^(K)]
```

At each sequence step:

```text
[i_t, f_t, g_t] = split(sigmoid(x_t W + h_(t-1) U + b))

for branch k:
    a_t^k = x_t W_x^k + q_(t-1)^k W_q^k
    z_t^k = KAN_k(a_t^k)
    q_t^k = alpha_k * z_t^k + beta_k * q_(t-1)^k

o_t = sigmoid(W_o concat(z_t^1,...,z_t^K) + b_o)
c_t = f_t * c_(t-1) + i_t * g_t
h_t = o_t * tanh(c_t)
```

On the selected TensorFlow path, the main candidate `g_t` is passed through the recurrent activation with the input and forget gates, so it is sigmoid-like and positive. KAN branches control the output gate. The base layer has no sampler, NQS normalization, Hamiltonian, or VMC objective.

Primary source: `TKAN/OriginalModel/tkan/tkan.py`.

### 5.2 One-dimensional snake TKAN-NQS

`SnakeTKANNQS` wraps TKAN behind a normalized autoregressive boundary:

```text
binary configurations [B,L^2]
  -> y-major serpentine traversal
  -> BOS [B,2], then one-hot previous spin
  -> TKAN state [h,c,q]
  -> Dense(2) probability logits
  -> Dense(2) phase values
  -> selected conditionals summed to log P and Phi
```

The fidelity version uses one B-spline KAN branch because the old upstream multi-branch reshape mixed batch examples. Its state dimensions at H128 are `h:[B,128]`, `c:[B,128]`, and `q:[B,2]`; it has 51,250 trainable parameters. It carries one global chain state and has no direct four-neighbour spatial state.

Primary sources: `TKAN/TKAN_NQS/OneDSnakeTKAN/model.py` and `summary.md`.

### 5.3 Seven corrected TKAN-NQS options

All seven use snake autoregression, H128, normalized conditionals, and a learned phase head. They differ in branch basis, width, depth, and readout:

| Option | Branch structure | Parameters | Numerical status |
|---|---|---:|---|
| 01 | Five B-spline orders 0-4, `A=2,D=2`, independent projection initialization | 52,438 | 200-step result |
| 02 | Five B-splines, `A=4,D=8` | 57,388 | 200- and 500-step results |
| 03 | Option-01-like recurrence plus SineKAN phase head | 55,254 | 200-step result |
| 04 | Five shallow SineKAN branches, `A=2,D=2,G=8` | 52,538 | 200-step result |
| 05 | Five shallow SineKAN branches, `A=4,D=8,G=8` | 57,828 | Main descendant lineage |
| 06 | Two spline plus three SineKAN branches, grids 7/8/9, `A=4,D=8` | 57,652 | 200-step result |
| 07 | Five three-layer SineKAN stacks, `4->4->4->4`, G8 | 56,128 | 200-step result |

Primary sources: `TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py` and `experimental_tkan.py`.

### 5.4 Option-05 spatial/KAN lineage

Option 05 was progressively extended while retaining a fundamentally one-chain TKAN state. The numerically best completed bare descendant has 60,475 parameters and approximately follows:

```text
h_main = h_chain + h_upper

for branch k:
    a_k = x_horizontal W_x,k
        + q_k W_q,k
        + h_main W_h,k
        + s_upper W_u,k
        + s_vertical_wrap W_w,k
        + alpha_k h_vertical_wrap W_hw,k
    z_k = SineKAN_k(a_k)

z = aggregate(concat(z_1,...,z_5))
[i,f,g0] = split(sigmoid(x_horizontal Kx + h_main Kh + b))
g = sigmoid(g0 + lambda * z)
c = f*c_prev + i*g + beta*i*tanh(z)
o = sigmoid(z)
h = o*tanh(c)
```

The cumulative mechanisms were:

1. direct same-column upper hidden context;
2. hidden-aware KAN branches;
3. KAN contribution to the main candidate;
4. signed KAN cell write;
5. direction-specific upper-spin branch input;
6. row-turn horizontal-spin reset;
7. causal vertical periodic spin closure;
8. cached first-row hidden contribution;
9. gentler probability-head initialization; and
10. a smaller initial forget bias.

This is not a true four-direction TKAN cell: the `c` and `q` states still travel globally along the snake, while spatial information is grafted in through auxiliary hidden/spin frontiers.

The many `Option05_*` directories are usually one-delta children or initialization sweeps. They must not be treated as independent model families or as one cumulative sequence unless their parent fields agree.

An earlier `Option05_PositionXY` arm appends normalized current-site `x,y`
coordinates to the recurrent input. It has 58,636 parameters. This changes both
available coordinate information and input fan-in/initialization, so it is not
an isolated test of whether coordinates are useful.

### 5.5 EKAN and global-spin-flip Z2 models

The EKAN/Z2 line tests fixed-site global spin flip `s_i -> 1-s_i`.

- `DropInZ2EKANTKANNQS` replaces only branch transforms with pair-equivariant EKAN; the whole NQS is not Z2 invariant.
- `FullyZ2EquivariantEKANTKANNQS` Reynolds-projects branch, recurrent, aggregation, probability, and phase maps.
- Later suites vary one versus five branches, LayerNorm, gated versus pure basis, Marshall phase, wide B-spline/Sine branches, and an accumulated half-bias Option-05 model.

Full projection roughly halves effective degrees of freedom. It constrains global spin flip, not spatial reflection, C4v, U(1), or gauge symmetry. A whole-configuration symmetry formula cannot be copied into an autoregressive conditional unless prefix causality and per-step normalization are proved.

Primary sources: `TKAN/TKAN_NQS/EKAN_Z2_Option05_NoChunk_L10_H128_S100_T200_Seeds101_103_20260824/{model.py,ekan_tf.py,z2_ekan.py}` and `TKAN/TKAN_NQS/Z2EKAN_Ablations_L10_H128_S100_T500_Seeds101_103_20260825/ablation_model.py`.

### 5.6 Original Moss square-lattice recurrent NQS

The open-boundary `MDGRU` is a two-neighbour tensorized cell. It forms an outer
product between concatenated left/upper hidden states and left/upper one-hot
spins, contracts separate tensors for candidate and update, and mixes the
candidate with a linear two-hidden-state carry. This open cell also has no reset
gate. No dedicated structured local production result for this open arm was
found in the workspace.

The periodic Moss `MDPeriodic` cell is GRU-like but has **no reset gate** and no separate cell state. At each site it receives four spin slots and four hidden slots:

```text
X = concat(x_1,x_2,x_3,x_4)       # [B,8] for binary spins
S = concat(h_1,h_2,h_3,h_4)       # [B,4H]
Z = concat(X,S)                    # [B,4(H+2)]

candidate = tanh(Z W + b)
update    = sigmoid(Z Wg + bg)
carry     = S Wmerge
h         = update*candidate + (1-update)*carry
```

Separate `Dense(2)` heads produce probability logits and, for the complex model, conditional phase values through `pi*softsign`. The wrapper performs ancestral sampling and supports optional U(1), C4v, parity/orbit handling. The original training code uses probability clipping/flooring and elementwise gradient clipping.

For the periodic complex model:

```text
parameters = 12 H^2 + 22 H + 4
H=69 -> 58,654
H=70 -> 60,344
```

The square and triangular folders share the cell form. The triangular wrapper adds triangular lattice maps, C2v/C6v options, possible sublattice-specific cells/heads, and phase averaging. No local structured triangular result is present.

Primary sources: `Moss/Square/RNN.py` and `Moss/Triangular/RNN.py`.

### 5.7 SineGRU

Despite its name, SineGRU is not TKAN. It preserves Moss's four spatial hidden slots, has no `c` state and no reset gate, and replaces the two direct linear spin contributions to candidate/update with five recurrent SineKAN branches:

```text
X = concat(four spin slots)        # [B,8]
S = concat(four hidden slots)      # [B,256] for H64

for branch k=1..5:
    a_k = X W_spin,k + q_k W_q,k  # [B,4]
    z_k = SineKAN_k(a_k)           # [B,8]
    q'_k = alpha_k*z_k + beta_k*q_k

Z = concat(z_1,...,z_5)            # [B,40]
candidate = tanh(Z Wcand + S Ucand + b)
update    = sigmoid(Z Wupd + S Uupd + bg)
carry     = S Wmerge
h         = update*candidate + (1-update)*carry
```

The five `q` states are global snake states; the four H64 hidden states are spatial. The branch path does not see the four hidden states in the base model. With the complex phase head, the total is 56,540 trainable parameters.

Primary sources: `TKAN/SineGRU/model.py` and `nqs.py`.

### 5.8 SineGRU derivatives

| Variant | Exact structural change | Parameters | Status |
|---|---|---:|---|
| ResidualAdded | Adds zero-start `[8,64]` affine corrections to candidate and update spin paths | 57,564 | Trained |
| HiddenProjection | Each branch additionally receives `S:[B,256] -> [B,4]` | 61,660 | Trained |
| BranchD12 | Branch state/output `D:8 -> 12`; aggregate `[B,60]` | 59,880 | Trained |
| HiddenH66 | Main hidden `H:64 -> 66` | 59,832 | Trained |
| SineGRUMLP | Each `SineKAN(4->8)` becomes `Dense(4->24,tanh,no bias)->Dense(24->8)` | 56,540 | Trained with fresh evaluation |
| WavGRU | Each branch becomes a three-wavelet-per-edge real-Morlet WavKAN | 56,540 | Trained |
| MOD | Replaces only `softmax(r)` with exact `r^2/sum(r^2)` | unchanged | Trained in several families |
| Spatial-q | Replaces global branch q with four-slot average, two-direction, or four-direction q frontiers | 56,540-57,140 | Trained |

`ResidualAdded` is not a Moss-first warm start: its SineKAN path is fully active at initialization and the new affine residual starts at zero.

### 5.9 SineGRU factor-isolation sequence

The sequence adds mechanisms cumulatively:

| Arm | Candidate spin path | Update spin path | q recurrence | Parameters |
|---|---|---|---|---:|
| `affine_no_q` | Direct affine | Direct affine | No | 50,564 |
| `candidate_kan_no_q` | Five stateless SineKAN branches | Direct affine | No | 54,252 |
| `candidate_kan_q` | Five recurrent SineKAN branches | Direct affine | Yes | 54,492 |
| `full_sinegru_q` | Recurrent SineKAN | Recurrent SineKAN context | Yes | 56,540 |

This is a functional-block sequence, not a parameter-matched capacity comparison.

Primary source: `TKAN/SineGRUFactorSequence/model.py`.

### 5.10 Conventional/direct GRU diagnostics inside Moss

The isolated Moss experiments define:

- `MDStandardGRU`: merges four hidden states first, then uses ordinary update/reset/candidate equations;
- `MDStandardGRUKANReset`: adds a zero-start SineKAN correction to the reset preactivation;
- `MDDirectDirectionalGRU`: lets update/reset see all directional states directly; reset-filtered directional states feed the candidate;
- `MDFactorialDirectGRU`: enables reset off/on and Moss-tied/independent initialization in a 2x2 factorial.

These models were built to determine whether failure comes from losing directional information, introducing reset dynamics, or mismatching initialization coordinates.

### 5.11 Moss-carry TKAN hybrid

This hybrid preserves the Moss candidate, update, carry, and heads, while allocating a global TKAN memory and KAN output correction:

```text
candidate_M = tanh([X,S]W+b)
update_M_logit = [X,S]Wg+bg
carry_M = S Wmerge

c' = f*c + i*g
value = candidate_M + lambda*(tanh(c')-candidate_M)
o = sigmoid(update_M_logit + gamma*KAN_output)
h = o*value + (1-o)*carry_M
```

One `c` and five `q` states are global snake states; this is not a four-direction multidimensional LSTM. Four arms allocate the same 105,950 parameters: exact-Moss mask, TKAN-memory only, KAN-output only, and full hybrid. `lambda` and `gamma` begin at zero where active.

Primary source: `TKAN/MossCarryTKANSequence/model.py` and `README.md`.

### 5.12 WavKAN substitutions inside Moss

Three independent arms replace exactly one Moss affine map:

- candidate `W`;
- update `Wg`; or
- carry `Wmerge`.

The full per-edge Morlet version has about 100k parameters. The shared version retains per-edge amplitudes but ties scale and translation across input edges for each output. It has 60,484 parameters, only 140 (`0.232%`) above H70 Moss.

The shared map is a constrained WavKAN derivative:

- real Morlet carrier;
- no BatchNorm, to preserve batch-independent NQS scoring;
- no inactive official base path;
- no output bias where Moss already supplies one;
- scale/translation sharing for the parameter budget.

These replacements preserve the successful Moss state routing. This is why they are a cleaner placement test than replacing the entire SineGRU branch package.

### 5.13 parityAffect and PINN line

`parityAffect` uses the periodic Moss-style H128 recurrence with separate amplitude and phase heads. Its arms are:

- `baseline`: no adapter, 199,428 parameters;
- `zero`: residual adapter with zero features;
- `neel`: checkerboard feature `(-1)^(x+y)`;
- `stripe`: features `(-1)^x` and `(-1)^y`.

The adapter is approximately `Dense(H+3 -> 139,tanh) -> Dense(139 -> H)` behind a trainable residual scale. Adapter arms have 235,697 parameters.

The PINN line adds coupling `g=J2/J1` at every autoregressive site and trains:

```text
VMC covariance objective
+ lambda_var * E |E_loc - E|^2
+ lambda_diff * E |d_g E_loc - d_g E|^2
```

It includes both path derivatives and Born score-function terms. Its phase head is linear because the TensorFlow `SoftsignGrad` path lacks the required second derivative. The H128 model has 234,805 parameters.

The TensorFlow, eager, and scalable folders are execution variants of the same architecture, not three models. The PyTorch port preserves the architecture and uses activation checkpointing to make L8 feasible.

### 5.14 Reference-only models

- `Fourier_TKAN` is actually the official AR-KAN time-series notebook repository. A pretrained classical AR model supplies fixed lag weights to a static FastKAN/MLP. It is not a recurrent KAN, a normalized probabilistic autoregressive generator, or an NQS.
- `KAN_NQS/2506.01891v4.pdf` describes a whole-configuration three-layer SineKAN wavefunction trained with local Metropolis sampling. It is not the local SineGRU and has no local implementation here.

## 6. Consolidated scientific results

Unless a row says otherwise, the main L10 screens use 100 samples/update, 500 Adam updates, learning rate `5e-4`, complex phase, and no Marshall/U(1)/C4v/parity. `T10` is a correlated training-tail summary.

| Experiment | Main result | Trend and evidence boundary |
|---|---|---|
| Original Moss H70, Heisenberg | Three-seed T10 `-0.653340 +/- 0.002000`; seeds `-0.653107`, `-0.655446`, `-0.651466` | Strongest completed multi-seed unconstrained baseline; no fresh checkpoint evaluation |
| Original Moss H69 | T10 `-0.487591` | One-unit width change and different initialization lead to a different basin in seed 101 |
| Seven TKAN options, 200 steps | Option 05 T10 `-0.564473`; next best Option 07 `-0.528090`; wide spline Option 02 `-0.490575` | Wide shallow Sine package is best in this one-seed short screen; not a general basis ranking |
| Matched L6 RNN64 vs corrected five-branch TKAN128, 100 steps | RNN T10 `-0.505024`; TKAN `-0.057971` | Correctness is validated, but TKAN optimization is much slower at this budget |
| L10 H118 Option-05 vs RNN64, 200 steps | TKAN `-0.526969`; RNN `-0.465710` | Opposite ordering from L6; illustrates seed/size/budget sensitivity rather than a stable winner |
| Option-05 plus current-site x/y coordinates, 200 steps | coordinate arm T10 `-0.466543`; former Option-05 `-0.564366`; delta `+0.097823` | Worse in seed 101, but coordinate content is confounded with larger fan-in and different initialization |
| Option-05 spatial/KAN program | Sine parent `-0.574497` -> current best bare half-forget-bias child `-0.649488`; Moss target `-0.653369` | About 95% of the one-seed gap is closed; no independent evaluation and heavy exploratory selection |
| Initial three-seed EKAN/Z2, 200 steps | Option-05 baseline `-0.517396 +/- 0.038634`; drop-in EKAN `-0.121482 +/- 0.019882`; full Z2 EKAN `-0.258925 +/- 0.152966` | Exact branch/full symmetry does not improve the short-budget result |
| Seven-arm Z2 study, 500 steps | five-branch full Z2 `-0.499807 +/- 0.000127`; Z2+Marshall `-0.589086 +/- 0.001503` | Marshall is the only consistent basin-changing arm; one drop-in seed is nonfinite, so that arm is not evaluable |
| Full-Z2 Option-05 descendants | Half-bias parent `-0.649488` becomes full-Z2 `-0.621555`; wide-Sine full-Z2 `-0.499995` | Projection alone is not a cure and reduces effective capacity |
| SineGRU base H64 | T10 `-0.499722`; fresh `-0.499199 +/- 0.000091`; `95.85%` exact Néel; `1%` unique; off-diagonal `-0.000044` | Clear classical support collapse |
| SineGRU factor sequence | affine/no-q `-0.493107`; candidate KAN/no-q `-0.499334`; +q `-0.499590`; full `-0.499783` | Candidate SineKAN accelerates entry to `-0.5`; q and update routing change little |
| SineGRU widening/residual/projection | Residual `-0.499571`; D12 `-0.499602`; H66 `-0.499888`; HiddenProjection `-0.498351` | More width/context/parameters do not escape the basin |
| WavGRU versus SineGRU | WavGRU T10 `-0.499824`; SineGRU `-0.499722` | Parameter-matched basis swap leaves the same failure class |
| MLP versus SineKAN inside SineGRU | fresh MLP `-0.499085 +/- 0.000166`; SineKAN `-0.499199 +/- 0.000091` | Both collapse; SineKAN is not necessary for the collapse |
| SineGRU Moss-compatible initialization factorial | Four fresh energies `-0.499191` to `-0.499479`; `94.1-96.0%` exact Néel | Copying compatible untrained Moss tensors does not rescue the active SineGRU architecture |
| SineGRU AGD/MOD | AGD T10 `-0.489182`; MOD `-0.574994`, off-diagonal `-0.177215`, 100% unique | Exact MOD restores support for this model/seed but is unstable and still behind Moss |
| Exact-MOD cross-family test | MOD minus softmax T10: Moss `+0.111667`, base Option 05 `+0.076563`, best-bare TKAN `+0.012361` | Exact MOD is worse for all three under unchanged Adam; the favorable SineGRU result is model-specific |
| SR/MinSR replacement | softmax SR/MinSR about `-0.1535`; MOD SR/MinSR about `-0.070` | Untuned LR/damping replacement fails badly; not evidence that tuned SR/MinSR cannot work |
| Spatial-q MOD | global q `-0.574994`; avg4 `-0.565535`; two-dir `-0.516373`; four-dir `-0.459311` | More explicit q routing monotonically worsens this one-seed MOD screen |
| Off-diagonal-only SineGRU | full-H fresh energy `-0.125009 +/- 0.001261`; off-diagonal `-0.024419`; 100% unique; connected ratio `0.683`; phase cosine `-0.058` | Removing diagonal shortcut restores connected support, but phase coherence and full physics remain poor |
| One-branch TKAN KAN vs matched MLP | KAN fresh `-0.548141 +/- 0.000888`; MLP `-0.118308 +/- 0.001050` | KAN is strongly better in this one-chain context; basis effect is placement-dependent |
| Conventional/merge-first GRU | H70 `-0.493794`; near-parameter H91 `-0.495357`; Sine-reset H91 `-0.495292` | A standard reset gate does not rescue Moss-style NQS |
| Direct-directional GRU | H70 `-0.492801`; near-budget H60 `-0.492844`; Moss control `-0.652859` | Restoring direct direction access is not sufficient while reset/topology/init also change |
| Moss reset x initialization factorial | reset-off tied `-0.654673`; reset-off independent `-0.654834`; reset-on tied `-0.491837`; reset-on independent `-0.653465` fresh | Failure is a reset-by-initialization interaction, not reset or independence alone |
| Moss initialization-package sequence | S0 Moss `-0.652714`; swap heads S1 `-0.490060`; swap Wmerge S2 `-0.653697`; swap candidate S3 `-0.491545` fresh | Candidate/carry/head coordinate compatibility flips the basin |
| Moss-carry TKAN hybrid | exact anchor `-0.491069`; memory `-0.491002`; KAN output `-0.492378`; full hybrid `-0.492665` fresh | In the unclipped Keras-3 harness, even the exact-Moss equation fails; hybrid gains improve diagonal, not off-diagonal energy |
| Full per-edge WavKAN in Moss, Heisenberg | candidate `-0.658285`; update `-0.655926`; carry `-0.656950`; control `-0.653212` | All improve in seed 101, but use 1.65-1.67x parameters and about 28-30x time |
| Shared near-matched WavKAN in Moss, Heisenberg | candidate `-0.657985`; update `-0.656309`; carry `-0.649406`; control `-0.652582` | Candidate/update gains survive at +140 params; carry reverses; about 40x slower, one seed |
| Shared WavKAN in Moss, J1-J2 seed 101 | candidate `-0.468238`; update `-0.429665`; carry `-0.432152`; control `-0.428661` | Candidate looks strongly favorable in this seed; motivates multi-seed confirmation |
| Shared WavKAN J1-J2, new three-seed suite | at step 500: Moss `-0.370933 +/- 0.095476`, candidate `-0.426980 +/- 0.002371`, update `-0.367779 +/- 0.104472`, carry `-0.430960 +/- 0.002583`; Moss at step 2000 `-0.453149 +/- 0.012489` | Candidate/carry accelerate early escape in all three seeds, dominated by slow Moss seed 1584; longer Moss is lower at the unequal requested endpoints |
| TensorFlow parityAffect/PINN L2 smoke | baseline evaluation `0.439222`; PINN g=0 `0.492910`, g=.5 `0.736298` after one update | Operational GPU/derivative smoke only; Hamiltonians differ and L2 J1-J2 has torus multiedges |
| parityAffect PINN L8 | baseline g=0 `-0.619049 +/- 0.000416`; PINN g=0 `-0.458811 +/- 0.000549`; PINN g=.5 `-0.298999 +/- 0.000609` | One-seed 10k-sample evaluation; end-to-end model/sample/phase/loss differences prevent attribution to PINN terms alone |

### 6.1 Seven-option result detail

| Option | Final E/N | Best row | T10 E/N | Time (s) |
|---|---:|---:|---:|---:|
| 01 independent spline | -0.160598 | -0.174710 | -0.157629 | 12,652.8 |
| 02 wide spline | -0.492715 | -0.504250 | -0.490575 | 11,720.5 |
| 03 Sine phase head | -0.161310 | -0.186800 | -0.166297 | 12,682.6 |
| 04 shallow narrow Sine | -0.386127 | -0.389978 | -0.378510 | 2,813.5 |
| 05 shallow wide Sine | -0.581821 | -0.581821 | -0.564473 | 2,964.3 |
| 06 spline/Sine hybrid | -0.493512 | -0.497331 | -0.491038 | 5,607.8 |
| 07 deep Sine | -0.526992 | -0.538588 | -0.528090 | 4,678.6 |

This screen supports the **complete shallow-wide-Sine package**, not “sine alone,” because basis, LayerNorm, initialization, and kernel implementation differ. It also shows that depth was harder to optimize at the same short budget.

### 6.2 Option-05 main lineage

Negative adjacent deltas are better. The `0.10x` and `0.12x` probability-head arms are alternative children of the same periodic parent, not cumulative steps.

| Stage | T10 E/N | Delta from immediate parent |
|---|---:|---:|
| Wide Sine parent | -0.574497 | - |
| Add direct upper hidden | -0.583130 | -0.008634 |
| Context-aware KAN branches | -0.594224 | -0.011094 |
| KAN-to-candidate coupling | -0.606427 | -0.012203 |
| Signed KAN cell write | -0.607108 | -0.000680 |
| Direction-specific upper-spin branches | -0.637800 | -0.030692 |
| Row-turn horizontal-spin reset | -0.638634 | -0.000833 |
| Vertical periodic spin closure | -0.644216 | -0.005583 |
| Add vertical wrap hidden | -0.644458 | -0.000242 |
| Probability head `0.10x` | -0.648222 | -0.003763 versus periodic parent |
| Probability head `0.12x` | -0.649076 | -0.004617 versus periodic parent |
| Forget bias `1 -> 0.5` on `0.12x` | -0.649488 | -0.000413 |
| Moss H70 target | -0.653369 | remaining gap 0.003880 |

The strongest single screening change is the direction-specific upper-spin branch. Spatial/causal context, periodic closure, and gentler output initialization dominate the gains. Extra width, generic gate injections, phase-only changes, or square-modulus output were not consistently helpful in this lineage.

The existing `Stage1_BareTKAN_Diagnosis_20260826/analysis-output/numeric-summary.csv` ranks 52 consolidated runs. Several later initialization/cell arms are not in that frozen table; the later half-forget-bias result is the numerically lowest completed T10 in the lineage. The micro probability-head sweep defines `0.11` and `0.115`, but only `0.115` has a result.

### 6.3 Why the SineGRU result is a support-collapse diagnosis

For a square Heisenberg state:

```text
E/N = E_diagonal/N + E_off-diagonal/N
```

The collapsed checkpoint has approximately:

```text
E_diagonal/N    = -0.499155
E_off-diagonal/N = -0.000044
E_total/N        = -0.499199
```

This is almost exactly the classical diagonal shortcut. It is not primarily a bad final phase-head range. If a connected spin-flipped configuration has amplitude ratio `rho` and relative phase `Delta Phi`, its off-diagonal contribution scales like:

```text
rho * cos(Delta Phi)
```

When `rho` is near zero, even a perfect phase cannot produce a large negative term. MOD and off-diagonal-only runs show that the core can keep connected amplitudes nonzero, so absolute representational incapacity is not established. Their remaining problem is learning the right joint amplitude/phase/diagonal structure stably.

### 6.4 Moss initialization interactions

Two experiments give the clearest architecture-level causal clues.

Reset factorial:

| Reset | Initialization | Fresh E/N | Off-diagonal E/N | Exact Néel |
|---|---|---:|---:|---:|
| off | Moss-tied | -0.654673 | -0.505282 | 0% |
| off | independent | -0.654834 | -0.505644 | 0% |
| on | Moss-tied | -0.491837 | -0.002152 | 61.4% |
| on | independent | -0.653465 | -0.503760 | 0% |

Initialization-package sequence:

| Stage | Cumulative change | Fresh E/N | Interpretation |
|---|---|---:|---|
| S0 | Moss package | -0.652714 | Quantum basin |
| S1 | independent heads | -0.490060 | Collapse |
| S2 | plus independent `Wmerge` | -0.653697 | Rescue |
| S3 | plus independent candidate | -0.491545 | Collapse again |

These are one-seed controlled results, but the effect sizes are far larger than fixed-checkpoint Monte Carlo error. They strongly support an initialization-coordinate compatibility mechanism. They do not prove one tensor is universally good or bad.

## 7. Newest J1-J2 multi-seed experiment

Path:

`Moss/Square/experiments/SharedWavKANJ1J2MultiSeed_L10_H70_J2p5_S100_OriginalT2000_WavT500_LR5e4_Seeds1584_3353_5808_GPU_20260904`

Planned design:

- seeds: 1584, 3353, 5808;
- original Moss: 2,000 updates/seed;
- candidate/update/carry shared-WavKAN arms: 500 updates/seed;
- common L10, J1=1, J2=0.5, 100 samples, Adam `5e-4`;
- 12 planned runs.

Completion status:

- original Moss: 3/3 complete;
- candidate WavKAN: 3/3 complete;
- update WavKAN: 3/3 complete;
- carry WavKAN: 3/3 complete;
- seed-5808 carry completed 500/500 rows at 05:13 CST with T10 `-0.429637`, final `-0.429145`, and best row `-0.433414` at step 497;
- all 12 planned endpoint `training.csv` and `result.json` artifacts now exist;
- the planned aggregate analysis was generated and retained all 10,500 training rows; no independent post-checkpoint evaluation was added.

The README's “production not yet started” line is stale.

Authoritative aggregate report:

`Moss/Square/experiments/SharedWavKANJ1J2MultiSeed_L10_H70_J2p5_S100_OriginalT2000_WavT500_LR5e4_Seeds1584_3353_5808_GPU_20260904/results/moss_shared_wavkan_j1j2_multiseed_20260904/analysis/analysis-report.md`

### 7.1 Equal-step and requested-endpoint results

| Arm | Endpoint | Mean T10 +/- seed SD |
|---|---:|---:|
| Original Moss | step 500 | `-0.370933 +/- 0.095476`, n=3 |
| Original Moss | step 2000 | `-0.453149 +/- 0.012489`, n=3 |
| Candidate WavKAN | step 500 | `-0.426980 +/- 0.002371`, n=3 |
| Update WavKAN | step 500 | `-0.367779 +/- 0.104472`, n=3 |
| Carry WavKAN | step 500 | `-0.430960 +/- 0.002583`, n=3 |

At the matched 500-step point, candidate minus original is:

```text
seed 1584: -0.163680
seed 3353: -0.001753
seed 5808: -0.002709
mean +/- SD: -0.056047 +/- 0.093214
```

Candidate is lower in all three seeds at step 500, but the mean is dominated by original seed 1584, which remains near `-0.260687` at that point. This supports **faster early optimization**, not a stable effect of magnitude `0.056`.

Carry minus original at the matched 500-step point is `-0.060027 +/- 0.094073`; carry is lower in all three seeds, but this mean is likewise dominated by original seed 1584. Update WavKAN is lower in two of three seeds and has a mean paired delta of `+0.003154 +/- 0.009688`, so it has no consistent advantage in this small set.

At the intentionally unequal requested endpoints, candidate-500 minus original-2000 is `+0.026169 +/- 0.011517`; original at 2,000 steps is lower in all three seeds. Therefore the current evidence does not support “candidate WavKAN has the better converged state.”

Carry-500 minus original-2000 is also positive in all three seeds, with mean `+0.022189 +/- 0.009988`. The 2,000-step original therefore beats both candidate and carry at the requested unequal endpoints.

The earlier seed-101 J1-J2 candidate result (`-0.468238`) is much better than the three new candidate endpoints (`-0.424367`, `-0.427577`, `-0.428996`). That favorable seed-101 result should be treated as a screening outlier until longer paired replication is complete.

## 8. Incomplete, failed, and superseded artifacts

| Artifact | Exact status and interpretation |
|---|---|
| `OneDSnakeTKAN/results/requested_l10_seed101_20260818` | Ten training steps completed: Heisenberg `0.494772 -> 0.492013 E/N`; J1-J2 `0.740987 -> 0.736566`. Requested 10,000-sample evaluations were stopped/discarded; no final evaluation or checkpoint. Integration smoke only. |
| `WideBSpline_FullZ2...` | Stopped by user while computing step 342; 341 rows, last `-0.497667`; no final result/checkpoint. |
| `LayerNormEKAN_Unconstrained...` | Source/contract setup only; no production result. |
| `Z2EKAN_Ablations.../z2_1branch_dropin/seed_102` | First nonfinite energy at step 201; the three-seed arm and all contrasts involving it are not evaluable. Do not rank NaN as worst. |
| Adaptive-grid EKAN diagnostic | Repeated projected grid refits became nonfinite after the second update; excluded from fixed-grid comparison. |
| `softmax_sr_failed_sigterm_step40` | Initial concurrent SR run received SIGTERM after 40 finite rows and no checkpoint. The completed standalone rerun is authoritative. |
| SineGRU Moss-init precursor | Complete, but used a former evaluation batching protocol. Do not combine it with the final full-batch four-arm factorial. |
| MossCarry exact-anchor precursor | A complete single anchor, but the `_v2` four-arm sequence is the authoritative comparison. Do not count both as independent seeds. |
| One-branch KAN-vs-MLP first launch | Failed before training because the runner resolved the workspace root incorrectly. The `_v2` result is authoritative. |
| Single-seed J1-J2 update arm | Interrupted after step 300 and resumed; energy rows are complete, but total timing is qualified. |
| Single-seed J1-J2 carry arm | Energy rows are complete; later timing overlapped unrelated GPU work, so raw total time is not a clean speed comparison. |
| parityAffect full transfer | Both workers reached about 29,000 L6 updates, then a worker died with SIGKILL before any planned final evaluation; no completed lattice-stage result. |
| parityAffect process-isolation transfer smoke | Tiny 123-parameter Neel/zero workers completed L6/L8 and produced energies around `0.287`/`0.133`; this validates launching/checkpoint transfer only, not H128 model quality. |
| TensorFlow PINN L8 | Static/eager attempts were computationally infeasible; eager mode recorded `ResourceExhaustedError` near 45.47 GiB. PyTorch activation-checkpointed port is the completed L8 route. |

## 9. Stored software/contract validation evidence

The folder contains 181 Python test files, but existence is not proof of a recent pass. Explicitly persisted pass claims include:

- OneDSnakeTKAN: 19 focused CPU tests;
- matched L6 RNN/TKAN: 11 tests;
- initial EKAN/Z2 comparison: 26 tests;
- SineGRU matched MLP: 14 tests;
- SineGRU off-diagonal-only: 6 tests;
- full per-edge Moss WavKAN: 26 tests;
- shared parameter-matched Moss WavKAN: 27 tests;
- J1-J2 seed-101 sequence: 35 tests and 2,000/2,000 retained analysis rows;
- J1-J2 multi-seed setup: 36 pre-run tests;
- TensorFlow PINN smoke: 6 isolated PINN tests and 9 parent parityAffect tests.

The test families check combinations of:

- autoregressive normalization by exact enumeration;
- sampler/scorer consistency;
- future-suffix causal independence;
- batch-permutation independence;
- finite nonzero gradients;
- exact Hamiltonian bonds and local-energy rows;
- parameter counts and source hashes;
- zero-delta or bitwise-paired initialization contracts;
- checkpoint restoration;
- GPU placement and real optimization updates.

Plotting/figure QA and complete CSV rows are artifact validation, not model-correctness tests.

## 10. Paper-search results and why the papers were found

There are four genuine search bundles and 59 experiment-specific `LITERATURE_RATIONALE.md` files. The 59 files are provenance notes that reuse literature; they are not 59 independent searches.

### 10.1 Search matrix

| Search bundle | Why it was run | Screening result | Main conclusion | Limit |
|---|---|---:|---|---|
| `20260830_sinegru-network-support` | Ask whether SineKAN, TKAN, or recurrent-KAN changes have actually escaped a wrong state; assess Moss-first residual, initialization, placement, bounded q, symmetry, grids, product branches, and teacher initialization | 37 screened; 2 high, 9 close, 11 exported at RCS>=5 | Only KAN 2.0 teacher initialization and SineKAN-NQS reflection/grid cases give direct or near-direct wrong-solution evidence; most local remedies remain hypotheses | Quick/OpenAlex-focused; no citation expansion; curve fit failed |
| `ar_kan_symmetry_standard_20260816_182351` | Map autoregressive/recurrent KAN, periodic bases, exact symmetry, physics, and code; look for an existing symmetry-aware normalized AR-KAN | 176 retrieved, 174 deduplicated/screened; 17 high, 41 close, 58 exported | No searched paper combines normalized AR factorization, KAN conditional maps, and exact nontrivial physical symmetry | Broad/noisy scoping search; coverage fields conflict and must be treated as unknown |
| `kan_autoregressive_recurrent_standard_20260903` | Find direct LSTM- or GRU-inspired KAN equations and distinguish recurrent placement from a serial KAN head | 179 screened; 13 high, 36 close, 49 exported | TKAN, KARN, KAGRN, candidate-only/all-map variants, and KAN-MADE occupy different categories; no classical recurrent KAN AR-NQS/VMC model was found | Stopped at 179/180 budget; Semantic Scholar unavailable; curve fit failed |
| `kan_nqs_suboptimal_trapping_standard_20260830` | Test whether KANs, NQSs, or their intersection favor suboptimal states relevant to classical Néel collapse | 279 screened; 24 high, 12 close, 36 exported | Conditional trapping exists, but no universal “KAN prefers Néel” result and no literal 2D autoregressive TKAN/Moss collapse precedent | Noisy retrieval; many preprints; coverage fit failed |

“Exported” means the local relevance threshold was met; it is not a formal PRISMA included-study count.

The AR/KAN/symmetry bundle has an internal coverage inconsistency: metadata/report says about 97%, `curve.json` says 66.7% with `fit_failed=true`, and PRISMA data report zero. Coverage is unknown; the search is a structured scoping map, not proof of saturation.

### 10.2 Key evidence streams

| Paper/family | Why it was selected | What it establishes | What it does not establish here |
|---|---|---|---|
| Genet & Inzirillo, TKAN | Defining recurrent KAN | LSTM-like h/c memory; recurrent KAN branches jointly control an output gate | Not GRU, not a normalized NQS, no VMC evidence |
| Moss et al., square RNN | Direct target-domain baseline | Normalized 2D AR-NQS, causal spatial recurrence, pseudo-periodic links, iterative lattice transfer | No KAN and no diagnosis of SineGRU failure |
| Hibat-Allah et al., RNN wavefunctions | Canonical AR-NQS contract | Ancestral normalized conditionals and multidimensional recurrence | No KAN |
| Shamim et al., SineKAN-NQS | Closest direct KAN-NQS study | Whole-configuration SineKAN, reflection sharing, severe grid anomaly, wrong-state trapping near a closing gap | Metropolis/non-AR and mostly 1D; not the local SineGRU cell |
| KAN-MADE | Strongest exact probabilistic KAN autoregression | Masks enforce an exact conditional density factorization | Feed-forward density estimator, not recurrent and not NQS |
| KAGRN | Strong peer-reviewed GRU-inspired KAN | Conventional update/reset gates with KARN-derived candidate features | Forecasting only; no normalized generative/VMC result |
| KARN | Direct recurrent KAN baseline | Ungated recurrent KAN transformation | No LSTM/GRU memory or density factorization |
| KAN-GRU preprint | Closest literal KAN replacement of update/reset/candidate maps | Such a cell can be implemented and trained | 2026 preprint, no NQS evidence |
| SOH-KLSTM / QKAN-LSTM | Candidate-only versus all-map placement taxonomy | Useful gate-placement precedents | Application/quantum-inspired forecasting, not local AR-NQS |
| AR-KAN | Explains `Fourier_TKAN` | Frozen AR lag weights followed by static FastKAN; almost-periodic forecasting bias | Not recurrent KAN, exact periodicity, or probabilistic autoregression |
| KAN 2.0 | Direct wrong-solution KAN example | Domain-wall basin and a successful smooth-teacher initialization in one task; priors can also trap | Non-recurrent/non-NQS; motivates a test, not a guaranteed cure |
| Bukov, Schmitt & Dupont | Closest frustrated 2D NQS mechanism | Correct-sector/full-basis controls still show a sign-learning attractor | Sign/phase attractor, not single-configuration support collapse |
| Szabó & Castelnovo | Independent NQS sign precedent | Neural states can favor simple Marshall-like signs | Not literal probability collapse |
| Jreissaty et al. | Probability-map motivation | Softmax scale may suppress fluctuations; MOD preserves normalized support | VMC gain is preliminary/model-dependent; not a drop-in guarantee |
| Retentive/spurious-mode/AR-Hubbard NQS work | Support and sampling mechanisms | Finite batches can lose or undertrain important modes | Adjacent evidence, not proof of this exact cause |
| RGA-KAN / FAIR KAN | KAN stability controls | Initialization and residual gating can prevent some stagnation; deep KANs can be unstable | PDE/non-NQS analogues |
| EKAN / FS-KAN / reflection SineKAN | Exact/near-exact symmetry mechanisms | Reynolds projection, orbit function tying, or whole-input reflection | Must be redesigned for causal normalized conditionals |

### 10.3 Local primary PDFs

1. `TKAN/2405.07344v4.pdf`: official TKAN v4. Its equations define recurrent KAN substates and the LSTM-like output gate. Its experiments are forecasting, not NQS/VMC.
2. `TKAN/2502.17144v3.pdf`: Moss square-lattice AR-NQS. It supports causal 2D recurrence, pseudo-periodic links, and iterative retraining. The paper reports an L10 periodic result near `-0.67151 E/N`.
3. `KAN_NQS/2506.01891v4.pdf`: SineKAN-NQS. It reports Metropolis trapping, reflection benefits, and a severe grid-commensurability anomaly. It is a whole-configuration model, not the local AR SineGRU.
4. `Fourier_TKAN/2509.02967v3.pdf`: AR-KAN. It uses pretrained classical AR coefficients before a static FastKAN and reports time-series results; it is not the local TKAN/NQS design.

### 10.4 Why experiment-level literature rationales exist

The 59 rationale files document the boundary between literature and local invention:

- spatial/causal paths were motivated by multidimensional RNN, PixelRNN, Hibat-Allah, and Moss work;
- gate/cell changes were motivated by LSTM/TKAN/KARN/KAGRN, Highway/ReZero, and related recurrence work;
- probability/phase tests were motivated by autoregressive-NQS output-scale, MOD, sign, and phase studies;
- symmetry tests transfer EKAN/Reynolds ideas to fixed-site global spin flip.

The exact local placements, scalar values, and cumulative Option-05 chain are proposed/tested local designs. They are not published architectures.

## 11. Cross-test trends

### Trend A: energy near `-0.5` is a recurring failure signature

SineGRU, MLP-SineGRU, WavGRU, widened SineGRU, hidden-projection SineGRU, conventional GRUs, and several Z2 variants all approach a narrow `-0.49` to `-0.50` basin. Where fresh diagnostics exist, this aligns with low support and negligible off-diagonal energy.

### Trend B: KAN placement matters more than the label “KAN”

- SineGRU candidate KAN accelerates collapse.
- One-branch TKAN KAN greatly outperforms a matched MLP.
- WavKAN as a full SineGRU branch replacement still collapses.
- WavKAN replacing only Moss candidate `W` improves multiple finite-budget screens.

There is no global KAN-versus-MLP ordering.

### Trend C: Moss-like success is basin-sensitive and initialization-sensitive

H70 Moss succeeds across seeds 101-103 on the unfrustrated task, whereas H69 seed 101 does not. Reset and initialization factorials switch abruptly between about `-0.49` and `-0.654`. This looks like a coordination problem among candidate/update/carry/head maps, not gradual undercapacity.

### Trend D: restoring diversity is necessary but not sufficient

MOD and off-diagonal-only training can restore unique support and connected ratios. Untuned SR/MinSR also avoids exact Néel samples. However, some of these states have very poor total energy or phase coherence. Diversity must be judged with energy decomposition and phase diagnostics.

### Trend E: symmetry can reduce the search space or destroy useful capacity

Global-spin-flip Z2 projection usually worsens short-budget performance. Marshall phase produces the strongest Z2-arm gain on the unfrustrated bipartite model, but it is a physics prior and is not valid as a default at `J2/J1=0.5`.

### Trend F: longer budgets change rankings

The current J1-J2 original Moss seeds keep improving between 500 and 2,000 updates and beat candidate-WavKAN's 500-step endpoints. A 500-step early-optimization win is not an asymptotic win.

### Trend G: computational cost is material

Shared WavKAN is almost parameter matched but roughly 40-80 times slower per post-trace update in the current implementation, depending on task/run; the completed three-seed J1-J2 ratios are about 79-81x. Full per-edge WavKAN is about 28-30 times slower and has many more parameters. Any claimed improvement must be reported both per update and per wall-clock budget.

## 12. Ranked failure diagnosis

### 12.1 Strongly supported observations

1. **Conditional-support collapse is the immediate SineGRU failure.** Direct checkpoint evidence shows near-deterministic conditionals, tiny unique support, high exact-Néel concentration, and almost zero off-diagonal energy.
2. **The off-diagonal-only objective demonstrates retained capacity for broad connected support.** It produces 100% unique samples and a much larger connected ratio, although it does not learn a good full state.
3. **The failure is not specific to the sine basis.** Matched MLP and WavGRU versions reach the same basin.
4. **Initialization-coordinate compatibility is decisive in Moss-like GRUs.** Factorial and cumulative tensor-swap tests cause large repeatable-within-seed basin flips.
5. **A successful spatial backbone should be preserved.** Candidate-only shared WavKAN inside H70 Moss is more promising than wholesale recurrent redesign.

### 12.2 Plausible but not fully isolated causes

1. **A diagonal-objective shortcut may trigger the collapse.** Changing to off-diagonal-only training restores support in one seed, which is consistent with this mechanism, but the changed objective does not causally isolate the diagonal term.
2. **Reset-path mismatch.** A reset gate applied asymmetrically to candidate versus update paths can break the correlation structure of Moss-tied initialization. The one-seed factorial is strong but needs paired-seed replication.
3. **Training-protocol/harness differences.** Historical Moss uses TensorFlow 2.17 legacy Keras, probability flooring, and gradient clipping. An exact-Moss equation/initialization in the unclipped Keras-3 MossCarry harness collapses. The responsible factor has not been isolated.
4. **One-chain spatial bottleneck.** Option-05 gains from upper/vertical context suggest the original snake TKAN underuses 2D causality, but it never becomes a true multidirectional TKAN.
5. **Phase/sign organization after support recovery.** Off-diagonal-only training finds amplitudes but weak phase cosine; frustrated-NQS literature predicts a difficult sign landscape.
6. **Sine/Wav/KAN conditioning.** Grid, initialization scale, depth, and gate placement can affect basin access, but none is a universal explanation.

### 12.3 Explanations the evidence does not support

- “The phase `pi*softsign` head alone causes collapse.” It does not control ancestral probabilities at fixed probability weights.
- “More hidden units or wider branches solve the issue.” H66/D12/projection tests remain collapsed.
- “Any residual path solves the issue.” ResidualAdded starts from an active SineKAN model and does not help.
- “SR/MinSR are worse than Adam in general.” Only one inherited LR/damping setting was tested.
- “MOD is universally better.” It helps the SineGRU seed-101 support but worsens Moss, base Option 05, and best-bare Option 05 under unchanged Adam.
- “KANs inherently prefer a Néel state.” No located paper or local cross-context result supports that universal claim.
- “Faster first 100 steps means greater expressivity.” Initialization, basin access, sampling, and optimizer geometry are confounded.

## 13. Recommended next program

The order matters. Do not combine multiple remedies in one first test.

### Step 0: close the artifact state

1. Preserve and review the generated J1-J2 aggregate report, per-seed contrasts, protocol audit, source hashes, and 10,500-row combined table.
2. Report equal-step (`500 vs 500`) and requested-endpoint (`2000 vs 500`) comparisons separately.
3. Record that seed-5808 carry completed normally after its intermediate checkpoints; do not retain the earlier partial-status wording.
4. Update the stale multi-seed README and the stale OriginalModel provenance documents in a separate, reviewable documentation change.

### Step 1: establish a gold baseline and isolate the harness

Use original H70 Moss as the anchor. Across paired seeds, compare one factor at a time:

1. original TF2.17/legacy-Keras source and training behavior;
2. same equation/initialization in the common Keras-3 harness;
3. gradient clipping on versus off;
4. probability floor/clip on versus off;
5. otherwise identical sampling, optimizer, and local-energy implementation.

This determines whether the MossCarry anchor failed because of clipping, runtime semantics, or another trainer difference. Historical clipping variants must be labelled as explicit protocol factors, not hidden defensive fixes.

### Step 2: replicate the reset/initialization mechanism

Repeat the 2x2 reset-off/on x tied/independent initialization factorial over at least five paired seeds. Predeclare fresh checkpoint energy and off-diagonal energy as primary outcomes. This is currently the clearest causal architecture experiment.

### Step 3: build a Moss-first nonlinear candidate

The recommended architecture experiment is:

```text
candidate = tanh(Moss_affine_candidate + epsilon * KAN_or_WavKAN_correction)
update    = original Moss affine update
carry     = original Moss Wmerge
heads     = original Moss heads
```

Requirements:

- initialize every retained Moss tensor from the same paired snapshot;
- place the nonlinear correction in the candidate only;
- use a zero or very small trainable gain. With a zero gain, verify a nonzero gain gradient at initialization and verify branch gradients only after the gain moves; use a small nonzero gain if immediate branch learning is required;
- keep update and carry maps affine until the candidate arm passes;
- compare SineKAN, shared WavKAN, and parameter-matched MLP corrections under identical initialization-output scale;
- do not call this existing `ResidualAdded`; that model starts from an active SineGRU rather than an active Moss affine base.

The shared-WavKAN candidate is the leading positive placement, but its current runtime is too high. Validate the scientific effect before changing/vectorizing its implementation; then confirm numerical equivalence after optimization.

### Step 4: use the correct training and evaluation ladder

For each retained arm:

1. exact/summed evaluation on L4 or L6 where feasible;
2. progressive `L6 -> L8 -> L10` checkpoint transfer rather than only fresh L10 starts;
3. at least five paired training seeds;
4. equal update budgets and an additional equal-wall-clock comparison;
5. fresh 10,000-sample checkpoint evaluation;
6. full diagnostic bundle:
   - total, diagonal, and off-diagonal `E/N`;
   - real local-energy variance or V-score;
   - mean/max conditional probability and conditional entropy;
   - unique fraction, collision-effective support, largest-mode fraction;
   - exact Néel and stripe fractions;
   - connected amplitude-ratio mean/median/distribution;
   - phase cosine/circular error on connected flips;
   - gradient norms and relevant gate statistics.

Exact small-lattice evaluation removes evaluation-sampling error and exposes
support and sector mistakes. To distinguish optimizer trapping from insufficient
expressivity or a constrained wrong sector, combine it with exact-objective
optimization/restarts, direct representational fitting, and explicit sector
checks.

### Step 5: controlled probability/optimizer studies

Keep these separate from the model study.

For softmax:

- compare probability-head initialization scales under paired seeds;
- consider a smaller probability-head learning rate or learning-rate decay as explicit factors;
- retain support diagnostics from the first updates.

For exact MOD:

- preserve `p_j=r_j^2/sum_k r_k^2` without denominator epsilon, flooring, mixtures, NaN replacement, or hidden clipping;
- test output gain, LR, regularized MinSR/SR damping, and sample count one factor at a time;
- use multiple seeds and fresh evaluation;
- reject a run as a cure unless energy, support, phase, and stability improve together.

For SR/MinSR:

- tune its LR and damping independently rather than inheriting Adam's values;
- validate the complex real-parameter gradient formulation on a fixed batch before production;
- do not infer failure of the method from the existing untuned screen.

PWO/other trust-region ideas remain proposed until a local fixed-batch equivalence test and implementation result exist. They should not be described as tested cures.

### Step 6: J1-J2-specific decisions

- Do not impose Marshall sign as a default at `J2/J1=0.5`.
- With the 12-run plan complete, decide whether candidate and carry WavKAN should be extended to 2,000 steps. The fair scientific comparison is equal steps; the fair engineering comparison is equal wall time.
- If the 40-80x per-step runtime remains, test a cheaper shared Sine/Fourier candidate correction with the same Moss-first placement before scaling to longer runs.
- Report the seed-1584 delayed escape explicitly; it is evidence of basin-access variance, not noise to average away.

### Step 7: PINN-specific control

Before attributing the L8 degradation to the PINN residuals, add an energy-only coupling-conditioned control with:

- identical architecture;
- identical linear/bounded phase choice;
- identical two-coupling sample split;
- identical initialization and optimizer.

Only then compare adding the variance and coupling-gradient residuals.

## 14. Success and stop criteria

A proposed model should advance only if all of the following hold:

1. source/protocol hash and causal/normalization tests pass;
2. at least five paired training seeds complete without hidden retry or repair;
3. fresh checkpoint energy improves over the matched baseline, not only the best training row;
4. improvement persists in off-diagonal energy and is not produced only by a more negative diagonal term;
5. support remains broad enough to expose connected flips;
6. phase diagnostics move in the physically correct direction;
7. the result is reported both per update and per wall-clock cost;
8. small-lattice exact fidelity/energy does not reveal a sampler or symmetry-sector artifact.

Stop or demote an arm when it repeatedly:

- remains near the classical reference with negligible off-diagonal energy;
- changes only exact-Néel fraction without improving physics;
- requires far more compute for an effect smaller than seed variability;
- wins only by a noisy best row;
- violates autoregressive causality or batch independence; or
- cannot be disentangled from multiple simultaneous changes.

## 15. Questions for the receiving GPT Pro

After reading this handoff, the useful tasks are:

1. Challenge the ranked failure diagnosis and identify the smallest experiment that could falsify it.
2. Design the Moss-first candidate-only nonlinear correction with an exact initialization/equality contract.
3. Specify the paired multi-seed protocol and primary/secondary metrics before code is changed.
4. Decide whether the current candidate-WavKAN signal justifies 2,000-step runs given its roughly 40-80x per-step cost.
5. Propose how to separate reset dynamics, initialization compatibility, clipping, and runtime/harness effects without changing more than one factor at a time.

The receiving model should not claim that a new architecture will work before these gates are run.

## 16. Recommended source-reading order

If the folder is available, read these in order:

1. `GPT_PRO_PROJECT_HANDOFF_2026-09-05.md` (this document)
2. `TKAN/OriginalModel/README.md`, then verify against live `TKAN/OriginalModel/tkan/tkan.py`
3. `Moss/Square/RNN.py`
4. `TKAN/SineGRU/README.md`, `model.py`, and `nqs.py`
5. `TKAN/TKAN_NQS/Stage1_BareTKAN_Diagnosis_20260826/analysis-output/analysis-report.md`
6. `TKAN/SineGRU/experiments/OffDiagonalOnly_L10_H64_A4_D8_G8_S100_T500_LR5e4_Seed101_GPU_20260903/results/offdiagonal_only_l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260903/analysis-output/analysis-report.md`
7. `Moss/Square/experiments/MossResetInitFactorial_L10_S100_T500_LR5e4_Seed101_GPU_20260902/results/moss_reset_init_factorial_l10_seed101_gpu1_20260902/analysis/analysis-report.md`
8. `Moss/Square/experiments/MossInitPackageSequence_L10_S100_T500_LR5e4_Seed101_GPU_20260902/results/moss_init_package_sequence_l10_seed101_gpu1_20260902/analysis/analysis-report.md`
9. `Moss/Square/experiments/SharedWavKANParameterMatchedSequence_L10_H70_S100_T500_LR5e4_Seed101_GPU_20260903/results/moss_shared_wavkan_parameter_matched_l10_h70_seed101_gpu1_20260903/analysis/analysis-report.md`
10. `Moss/Square/experiments/SharedWavKANJ1J2MultiSeed_L10_H70_J2p5_S100_OriginalT2000_WavT500_LR5e4_Seeds1584_3353_5808_GPU_20260904/results/moss_shared_wavkan_j1j2_multiseed_20260904/analysis/analysis-report.md`
11. the four `paper-search-results/*/summary.md` and `query_plan.json` files

## 17. Bottom line

The present model failure is best understood as an **optimization-and-support failure mediated by architecture and initialization**, not as a simple lack of expressive power. The strongest next move is to preserve the successful Moss recurrence and test one small, candidate-only nonlinear correction under paired initialization, multi-seed training, equal budgets, fresh evaluation, and full support/phase/energy diagnostics. Interpret and lock the completed J1-J2 evidence before adding another model family.

## Appendix A. Frozen 52-run bare-TKAN screen

This is the complete ranking stored in
`TKAN/TKAN_NQS/Stage1_BareTKAN_Diagnosis_20260826/analysis-output/numeric-summary.json`.
It is frozen historical evidence, sorted by T10 energy. It includes repeated
parents/controls as comparison rows and predates the later half-forget-bias
child. Every row is seed 101; differences are descriptive.

| Label | Category | Parameters | T10 E/N | Gap to Moss T10 |
|---|---|---:|---:|---:|
| Moss bare H70 | requested baseline | 60344 | -0.653369 | 0 |
| Probability init 0.12× | optimization/initialization | 60475 | -0.649076 | 0.004293 |
| Probability init 0.10× | optimization/initialization | 60475 | -0.648222 | 0.005147 |
| Spin-kernel init σ=0.02 | optimization/initialization | 60475 | -0.647963 | 0.005405 |
| 0.10× init, no wrap hidden | spatial/periodic | 60470 | -0.647141 | 0.006228 |
| LR half after 400 | optimization/initialization | 60475 | -0.646137 | 0.007232 |
| Probability init 0.16× | optimization/initialization | 60475 | -0.645681 | 0.007687 |
| Probability init 0.08× | optimization/initialization | 60475 | -0.6445 | 0.008868 |
| Vertical wrap spin + hidden | spatial/periodic | 60475 | -0.644458 | 0.00891 |
| Vertical periodic-wrap spin | spatial/periodic | 60470 | -0.644216 | 0.009153 |
| Probability init 0.14× | optimization/initialization | 60475 | -0.641611 | 0.011758 |
| Probability init 0× | optimization/initialization | 60475 | -0.63917 | 0.014199 |
| Row-turn spin reset | spatial/periodic | 60430 | -0.638634 | 0.014735 |
| Directional upper-spin branches | spatial/periodic | 60430 | -0.6378 | 0.015568 |
| Upper-spin probability residual | KAN pathway | 60434 | -0.637583 | 0.015786 |
| Probability init 0.115× | optimization/initialization | 60475 | -0.636111 | 0.017257 |
| Rank-1 main vertical hidden | spatial/periodic | 60987 | -0.635896 | 0.017473 |
| Tied vertical-wrap spin | spatial/periodic | 60435 | -0.635473 | 0.017895 |
| Probability init 0.20× | optimization/initialization | 60475 | -0.635069 | 0.0183 |
| LR half after 350 | optimization/initialization | 60475 | -0.634431 | 0.018937 |
| Local probability residuals | KAN pathway | 60487 | -0.634052 | 0.019317 |
| Horizontal periodic-wrap hidden | spatial/periodic | 60480 | -0.633695 | 0.019673 |
| Upper-spin branches, no cell write | KAN pathway | 60429 | -0.630425 | 0.022943 |
| Probability init 0.30× | optimization/initialization | 60475 | -0.629856 | 0.023513 |
| Spin-kernel init σ=0.04 | optimization/initialization | 60475 | -0.627584 | 0.025784 |
| Separate vertical-hidden branch map | spatial/periodic | 62990 | -0.62653 | 0.026839 |
| Wrap spin in candidate | spatial/periodic | 60726 | -0.626527 | 0.026842 |
| A5/D8 branch bottleneck | spatial/periodic | 61540 | -0.626121 | 0.027248 |
| Branch vertical-hidden scales | spatial/periodic | 60435 | -0.625019 | 0.028349 |
| Upper spin in candidate | spatial/periodic | 60686 | -0.624756 | 0.028613 |
| Upper spin in all main gates | spatial/periodic | 61198 | -0.622821 | 0.030548 |
| Vertical cell-state scale | spatial/periodic | 60431 | -0.62243 | 0.030938 |
| Horizontal periodic-wrap spin | spatial/periodic | 60470 | -0.619612 | 0.033757 |
| Signed KAN cell write | KAN pathway | 60390 | -0.607108 | 0.046261 |
| Scalar KAN candidate coupling | KAN pathway | 60389 | -0.606427 | 0.046941 |
| Scalar KAN candidate coupling [option05_vector_kan_candidate_coupling_l10_h128_s100_t500_seed101_no_chunk_20260825] | KAN pathway | 60516 | -0.596305 | 0.057064 |
| Context-aware KAN branches | KAN pathway | 60388 | -0.594224 | 0.059145 |
| Square-modulus output | optimization/initialization | 60475 | -0.586336 | 0.067032 |
| Fixed vertical hidden | spatial/periodic | 57828 | -0.58313 | 0.070238 |
| Phase-first schedule | phase/candidate | 57828 | -0.579184 | 0.074184 |
| Deduplicated vertical hidden | KAN pathway | 57828 | -0.578317 | 0.075052 |
| Vertical branch substates | spatial/periodic | 60389 | -0.57817 | 0.075199 |
| Residual phasor phase head | phase/candidate | 60408 | -0.577459 | 0.07591 |
| Scaled vertical hidden | spatial/periodic | 57956 | -0.576637 | 0.076731 |
| LayerNorm Z2-EKAN | requested baseline | 57648 | -0.575654 | 0.077715 |
| SineKAN parent | requested baseline | 57828 | -0.574497 | 0.078872 |
| Rank-4 vertical gates | spatial/periodic | 59876 | -0.573868 | 0.079501 |
| Signed-tanh candidate | phase/candidate | 57828 | -0.569394 | 0.083975 |
| Probability-only vertical context | KAN pathway | 57828 | -0.537468 | 0.115901 |
| Tied vertical spin | spatial/periodic | 57828 | -0.520374 | 0.132995 |
| Phase-only vertical context | phase/candidate | 57828 | -0.499494 | 0.153875 |
| Wide B-spline | requested baseline | 57388 | -0.499327 | 0.154041 |

Later completed children not present in this frozen table are summarized in
Section 6.2. The most important is forget bias `1 -> 0.5` on the `0.12x`
probability-head parent, with T10 `-0.649488`. Do not overwrite the frozen
table or relabel it as the current complete result registry.

## Appendix B. Later Option-05 children absent from the frozen screen

These are completed 500-step seed-101 children whose result paths are not in
the frozen 52-row Stage-1 registry. Raw arm identifiers are retained to avoid
inventing a cumulative lineage.

| Arm identifier | Parameters | T10 E/N |
|---|---:|---:|
| option05_012_probability_init_half_forget_bias | 60475 | -0.649488 |
| option05_half_bias_output_gated_hidden_shortcut | 60476 | -0.649424 |
| option05_half_bias_gatewise_vertical_hidden_scale | 60478 | -0.648596 |
| option05_half_forget_bias_vector_kan_cell_write_scale | 60602 | -0.648267 |
| option05_half_forget_bias_scalar_centered_vector_kan_cell_write | 60603 | -0.647105 |
| option05_012_probability_init_zero_forget_bias | 60475 | -0.646318 |
| option05_half_bias_main_candidate_tanh_residual | 60476 | -0.646095 |
| option05_half_forget_bias_candidate_kan_scale_init_008 | 60475 | -0.645363 |
| option05_half_bias_complementary_hidden_carry | 60476 | -0.645135 |
| option05_half_forget_bias_candidate_bias_minus_05 | 60475 | -0.644435 |
| option05_half_forget_bias_probability_hidden_centering | 60476 | -0.639695 |
| option05_best_bare_main_gate_gaussian_init_sigma008 | 60475 | -0.638326 |
| option05_012_probability_init_forget_bias_07 | 60475 | -0.636644 |
| option05_half_forget_bias_probability_logit_scale_095 | 60475 | -0.63532 |
| main_vertical_boundary_hidden | 60476 | -0.635133 |
| option05_half_forget_bias_probability_init_010 | 60475 | -0.633443 |

These arms are alternative descendants, not a single cumulative improvement
chain. In particular, the `0.10x` probability initialization applied after
the half-forget-bias parent is worse than the half-bias parent itself.
