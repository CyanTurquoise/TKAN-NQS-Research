# Statistics appendix

- Independent seeds per arm: 3 (1584, 3353, 5808).
- Training rows: 2,000 per original-Moss run and 500 per WavKAN run.
- Total rows: 10,500, retained without filtering.
- Trajectory smoothing: trailing-10 arithmetic mean.
- Per-step bands: within-step Monte Carlo SEM from 100 samples.
- Aggregate bands/error bars: sample SD across the three run seeds.
- No p-values or confidence intervals are reported for n=3.
- Matched contrasts use the last 10 rows through step 500 for every model.
- Requested-endpoint contrasts use WavKAN step 500 minus Moss step 2,000.
- No independent post-checkpoint evaluation was performed.
