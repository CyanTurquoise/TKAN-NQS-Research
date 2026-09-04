# Moss reset-by-initialization factorial: seed-101 result

## Answer

Within the requested single seed, neither reset filtering nor independent
initialization is harmful by itself. The destructive condition is their
interaction with the Moss-tied candidate/update system: A, B, and D reach the
Moss basin, while only C (reset on + Moss-tied initialization) collapses.

| Arm | Last-10 train E/N | Fresh E/N ± MC SE | Off-diagonal E/N | Exact Neel | Unique fraction |
|---|---:|---:|---:|---:|---:|
| Reset off, tied | -0.65273112 | -0.65467250 ± 0.00037993 | -0.50528248 | 0.000 | 1.000 |
| Reset off, independent | -0.65395227 | -0.65483427 ± 0.00038620 | -0.50564430 | 0.000 | 1.000 |
| Reset on, tied | -0.49207298 | -0.49183726 ± 0.00036103 | -0.00215225 | 0.614 | 0.042 |
| Reset on, independent | -0.65443149 | -0.65346473 ± 0.00040724 | -0.50375973 | 0.000 | 1.000 |

## Mechanism

The two reset-on arms have similar raw reset means
(0.575 tied versus 0.574 independent), and the
successful independent arm attenuates the directional state more strongly
(0.620 versus 0.698).
Therefore attenuation magnitude alone does not explain failure.

What differs is retained candidate/update correlation: the failed tied arm has
preactivation correlation 0.514,
whereas the successful independent reset arm has
0.108. When the same initial
transformation is applied to raw state for the update path but reset-filtered
state for the candidate path, the formerly aligned Moss pair becomes a
mismatched feedback system. It collapses to 61.4% exact Neel samples and loses
almost all off-diagonal energy.

## Factorial contrasts

Fresh-evaluation energy differences use left minus right; positive is worse:

- Reset effect under tied initialization (C-A): +0.16283524 E/N.
- Reset effect under independent initialization (D-B): +0.00136954 E/N.
- Independent-init effect with reset off (B-A): -0.00016177 E/N.
- Independent-init effect with reset on (D-C): -0.16162747 E/N.
- Interaction: -0.16146570 E/N.

## Evidence boundary

This is a controlled one-seed result, as requested. Arm A reproduces the Moss
basin and passed exact initialization/function gates, making the within-seed
factor attribution valid. It does not establish that the interaction repeats
across seeds. The 2,000 evaluation samples estimate Monte Carlo uncertainty for
each fixed checkpoint; they are not independent training replicates.
