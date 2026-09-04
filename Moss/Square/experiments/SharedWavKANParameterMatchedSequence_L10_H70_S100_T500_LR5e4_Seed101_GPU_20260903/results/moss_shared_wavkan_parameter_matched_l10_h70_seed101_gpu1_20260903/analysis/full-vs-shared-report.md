# Full versus shared-WavKAN comparison

The primary cross-experiment quantity is each variant's last-10 energy difference
from the fresh original Moss control in the same sequence. This avoids treating
small stochastic differences between the two separately run controls as a
WavKAN-sharing effect.

| Placement | Full delta E/N | Shared delta E/N | Shared minus full effect | Parameter reduction |
| --- | ---: | ---: | ---: | ---: |
| Candidate W | -0.00507271 | -0.00540347 | -0.00033076 | 40,180 (39.91%) |
| Update Wg | -0.00271362 | -0.00372779 | -0.00101418 | 40,180 (39.91%) |
| Carry Wmerge | -0.00373794 | +0.00317590 | +0.00691384 | 39,060 (39.24%) |


Negative energy differences are better. Sharing preserves the candidate and
update improvements under a near-Moss parameter count, but reverses the carry
effect in this one-seed finite-budget comparison. This is descriptive and does
not establish a seed-general ranking.
