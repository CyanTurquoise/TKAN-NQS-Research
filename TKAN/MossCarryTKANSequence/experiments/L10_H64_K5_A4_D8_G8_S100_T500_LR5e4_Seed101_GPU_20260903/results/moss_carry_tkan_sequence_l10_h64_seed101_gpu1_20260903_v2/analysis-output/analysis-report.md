# Moss-carry TKAN sequence analysis

## Answer

All four arms began from an exactly paired Moss wavefunction. Fresh checkpoint
energies and support diagnostics are summarized below. Negative energy
differences favor the added mechanism.

None of the four fresh checkpoints crossed below the classical -0.5 reference.
Exact-Neel fractions ranged from 56.90% to 65.85%, and every off-diagonal
contribution had magnitude below 0.00251 per site.

| Arm | Last-10 E/N | Fresh E/N +/- MC SE | Off-diagonal E/N | Exact Neel | Unique | Final lambda | Final gamma |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact Moss anchor | -0.49126513 | -0.49106890 +/- 0.00031380 | -0.00250889 | 0.5690 | 0.0290 | 0.000000 | 0.000000 |
| TKAN memory | -0.49096200 | -0.49100193 +/- 0.00030896 | -0.00132195 | 0.5930 | 0.0230 | -0.065781 | 0.000000 |
| KAN output | -0.49263538 | -0.49237809 +/- 0.00034245 | -0.00099311 | 0.6585 | 0.0320 | 0.000000 | 0.155932 |
| Full hybrid | -0.49283865 | -0.49266481 +/- 0.00031122 | -0.00185486 | 0.6415 | 0.0245 | -0.059172 | 0.126519 |

The full hybrid changed fresh total energy by -0.00159591 E/N, but changed the
off-diagonal contribution by +0.00065403 E/N (less negative) and exact-Neel
concentration by +0.0725. Its lower total energy therefore came from a more
negative diagonal component, not improved quantum off-diagonal support.


## Factorial fresh-energy contrasts

- TKAN-memory effect without KAN: +0.00006697 E/N.
- TKAN-memory effect with KAN: -0.00028673 E/N.
- KAN-output effect without TKAN memory: -0.00130919 E/N.
- KAN-output effect with TKAN memory: -0.00166288 E/N.
- Interaction: -0.00035369 E/N.

## Evidence boundary

This is one independent training seed. The 2,000-sample MC SE describes
sampling uncertainty for each fixed checkpoint, not training-seed uncertainty.
Training rows are correlated optimizer states and no inferential test is made.
The anchor uses the Moss equation and fresh Moss initialization under the common
unclipped full-hybrid-compute harness; its runtime is not original Moss runtime.
