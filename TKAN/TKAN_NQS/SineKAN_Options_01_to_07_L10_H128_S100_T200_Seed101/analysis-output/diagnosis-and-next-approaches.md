# TKAN_NQS structural diagnosis and next approaches

## Material Passport

- Origin: `experiment-agent`, run mode; `results-analysis`; Nature-figure Python backend.
- Date: 2026-08-20.
- Status: verified one-seed screening experiment, not a general architecture ranking.
- Run root: `results/l10_h128_s100_t200_seed101_20260820`.
- Shared protocol: periodic square Heisenberg, L=10, H=128, 100 samples/update,
  200 updates, Adam `5e-4`, seed 101, no final evaluation.
- Isolation: all implementation and results are contained in this new folder. The
  recorded original-source hashes still match.

## Result summary

| Option | Structure | Parameters | Final E/site | Best E/site | Last-10 mean | Training time (s) |
|---|---|---:|---:|---:|---:|---:|
| 01 | independent input/state projections, spline A2/D2 | 52,438 | -0.16059822 | -0.17471006 | -0.15762871 | 12,652.83 |
| 02 | wider spline A4/D8 | 57,388 | -0.49271542 | -0.50425014 | -0.49057477 | 11,720.54 |
| 03 | SineKAN phase head, spline A2/D2 | 55,254 | -0.16130995 | -0.18680012 | -0.16629678 | 12,682.64 |
| 04 | shallow Sine branches A2/D2, G8 | 52,538 | -0.38612698 | -0.38997807 | -0.37850996 | 2,813.46 |
| 05 | shallow Sine branches A4/D8, G8 | 57,828 | **-0.58182076** | **-0.58182076** | **-0.56447290** | **2,964.31** |
| 06 | two spline plus three Sine branches A4/D8 | 57,652 | -0.49351215 | -0.49733067 | -0.49103833 | 5,607.78 |
| 07 | three-layer Sine branches A4/D4, G8 | 56,128 | -0.52699196 | -0.53858841 | -0.52809034 | 4,678.63 |

Every arm produced 200 finite rows, a TensorFlow checkpoint, result JSON, and
PNG/SVG/PDF/TIFF figure exports. There is one seed per arm, so no p-value,
across-seed confidence interval, or significance claim is valid.

## What the contrasts show

1. **Branch-state width is the largest demonstrated structural lever.** Option 5
   versus option 4 is the clean width contrast within the same five shallow Sine
   branches. Increasing A2/D2 to A4/D8 lowers the last-10 mean by
   `0.18596293/site` for only 5,290 additional parameters. Option 2 versus option 1
   points in the same direction, but that pair is confounded by projection
   initialization.

2. **The shallow Sine package outperforms the spline package at matched A4/D8.**
   Option 5 lowers the last-10 mean by `0.07389813/site` relative to option 2 and
   uses only 25.3% of its training time. This comparison changes the basis,
   removes the spline branch's LayerNorm, and uses SineKAN frequency/phase and
   LeCun amplitude initialization. It supports that package, not “sine alone.”

3. **A Sine phase head alone is insufficient.** Option 3 changes the early escape
   dynamics, but its last-10 improvement over option 1 is only `0.00866807/site`,
   with larger late-window fluctuation. There is no otherwise-identical shared-init
   Dense-phase control, so even that small difference is not causally isolated.

4. **The hybrid does not supply complementary accuracy.** Option 6 and option 2
   have nearly identical last-10 means (difference `-0.00046356/site`). Option 6
   costs 1.89 times as much training time as option 5 while ending
   `0.07343457/site` higher. The hybrid is an interpolation, not a winner.

5. **Depth is optimization-limited in this placement.** Option 7 spends about the
   first 70 updates near the positive-energy basin, then descends sharply. Its
   last-10 mean remains `0.03638256/site` above option 5 and it costs 1.58 times
   as much. This is not an isolated depth test because option 7 uses A4/D4 while
   option 5 uses A4/D8.

6. **Independent projection initialization is not enough by itself.** Option 1
   verifies that the formerly identical input/state projection tensors can be
   separated and trained, but no shared-init A2/D2 Dense-head control was run.
   Its poor result cannot establish whether independence helped or hurt.

## Most plausible roots of the former TKAN_NQS degradation

### 1. The recurrent KAN state was too narrow

The strongest experimental evidence is the A2/D2 to A4/D8 improvement. In the
former design, five two-dimensional branch states controlled a 128-dimensional
output gate. Equal H therefore hid a severe internal bottleneck. Equal H also does
not match total capacity: these arms contain 52,438–57,828 parameters, while the
parityAffect H128 baseline contains 199,428.

### 2. The spline branch package was poorly conditioned for this recurrent role

The A4/D8 Sine package beats the A4/D8 spline package while running much faster.
The likely contributors are globally supported smooth sine features, preservation
of branch-input magnitude because there is no LayerNorm, and the paper-style
frequency/phase and LeCun initialization. This experiment does not separate those
three contributors.

### 3. Phase learning matters, but it is secondary to recurrent-state capacity

Option 3's very fast initial drop shows that nonlinear phase readout can change
escape from initialization. Its weak and noisy late result shows that the readout
cannot compensate for a narrow recurrent state. The square Heisenberg ground state
also has a known Marshall sign structure, while this protocol intentionally forced
the network to learn phase without that prior.

### 4. The shared one-dimensional TKAN core and snake geometry remain limiting

All seven models retain the TKAN update in which all three input/forget/candidate
projections pass through a sigmoid. That positive candidate can drive a contractive
positive-memory fixed point. They also retain a single snake state, so vertical
square-lattice neighbours can be separated by O(L) recurrent steps. The original
2D RNN instead passes horizontal and vertical neighbour states directly. The 2D
RNN literature explicitly motivates multidimensional recurrence for this reason,
and tensorial RNN work finds direct vertical information flow and multilinear
memory useful for 2D entanglement. [RNN wavefunctions](https://arxiv.org/abs/2002.02973),
[tensorial RNN](https://arxiv.org/abs/2206.12363)

### 5. This is a short fresh-L10 Adam screen, not a production convergence test

The RNN literature uses iterative retraining from smaller lattices, and the
square-lattice study reports systematic improvement with longer training rather
than fresh starts at every size. [Square-lattice recurrence study](https://arxiv.org/abs/2502.17144)
The symmetry/annealing work used 100 samples but 100,000–150,000 updates for its
square-lattice results, together with Marshall sign and, for its strongest arm,
U(1)/C4v constraints. [Symmetry and annealing study](https://arxiv.org/abs/2207.14314)
Therefore, 200 updates diagnose optimization accessibility; they do not measure
asymptotic expressivity.

## Paper-grounded next approaches

1. **Confirm option 5 before combining anything else.** Repeat the locked option-2
   versus option-5 and option-4 versus option-5 contrasts over predeclared seeds
   101, 202, and 303. Treat seed-level last-window energy as the comparison unit.

2. **Use progressive lattice transfer.** Train the wide shallow-Sine TKAN first at
   L6, then L8, then L10 without reinitializing the model. This directly follows
   the iterative-retraining strategy used successfully for recurrent square-lattice
   wavefunctions. [Moss et al.](https://arxiv.org/abs/2502.17144)

3. **Build a causal 2D TKAN as a separate architecture study.** Carry the complete
   TKAN state bundle `[h,c,q1,...,q5]` along horizontal and vertical causal edges,
   rather than flattening the square to one memory chain. A multilinear merge is
   better supported by 2D/tensorial RNN results than merely adding more branch
   depth. [Tensorial RNN](https://arxiv.org/abs/2206.12363)

4. **Factor the Sine package.** At fixed A4/D8 and seeds, separately compare
   spline with/without LayerNorm, spline versus Sine under matched projection and
   amplitude initialization, and G7/G8/G9. The SineKAN NQS paper reports a serious
   phase-grid alignment failure for certain dimension/grid combinations and warns
   against treating G8 as universal. [SineKAN NQS paper](https://arxiv.org/html/2506.01891v4),
   [official implementation](https://github.com/ereinha/SineKAN_NQS/blob/main/sym_sinekan.py)

5. **Test optimization geometry separately.** If a longer wide-Sine run plateaus,
   compare Adam with stochastic reconfiguration or MinSR without changing the
   architecture. MinSR was designed to make quantum-natural-gradient training
   practical when the parameter count exceeds the sample count. [MinSR](https://www.nature.com/articles/s41567-024-02566-1)

6. **Use exact physics constraints only in a declared physics-informed phase.**
   Marshall rotation, exact U(1) conditional masking, and square-lattice C4v
   symmetry are literature-backed ways to reduce the search space. For the
   unfrustrated square model, the cited study found no need to prioritize
   annealing. [Symmetry and annealing](https://arxiv.org/abs/2207.14314)

7. **Run controlled initialization/output studies.** Recent autoregressive-NQS
   work shows that initialization scale and softmax output can strongly affect
   entanglement and convergence. Test initialization scale and, separately, a
   normalized square-modulus conditional output before changing the TKAN core.
   [Entanglement and optimization in autoregressive NQS](https://doi.org/10.1103/t2cg-kr7y)

8. **Do not prioritize deeper recurrent Sine branches yet.** If revisited, compare
   shallow and deep branches at identical A/D and parameter count, initialize the
   deep model hierarchically from the shallow one, and allocate a longer budget.

## Comparison boundary with the KAN_NQS paper and original RNN

The SineKAN NQS paper uses a three-layer whole-configuration model, typically
1,024 samples, about 34,000 updates, zero-magnetization/Marshall treatment, and
often reflection symmetry. Its headline energies cannot be attributed to the
Sine basis alone or compared numerically with this 2D autoregressive 200-step
screen. [Paper](https://arxiv.org/html/2506.01891v4)

This seven-arm study also did not include a fresh L10 parityAffect control.
Consequently it identifies likely causes of the former TKAN degradation, but it
does not establish that option 5 now beats or still trails the original RNN under
an exactly matched L10 protocol. That requires a fresh serial control with the
same lattice, seed, samples, steps, learning rate, and declared H/parameter-count
comparison.
