# Signed-tanh candidate ablation

## Question

Does replacing only the Option-5 main sigmoid candidate with a signed tanh
candidate remove its late-stage plateau under the locked bare protocol?

## Result

| Model | Parameters | Final E/site | Best E/site | Last-10 mean | Entropy proxy | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Moss | 60,344 | -0.6532379913 | -0.6597078705 | -0.6533686981 | 59.564 | 43.567 |
| Parent SineKAN | 57,828 | -0.5669020844 | -0.5851843262 | -0.5744965286 | 43.803 | 93.339 |
| Signed-tanh candidate | 57,828 | -0.5759538269 | -0.5852849579 | -0.5693940277 | 35.102 | 90.438 |

- Variant minus parent last-10 energy: `+0.0051025009/site`.
- Variant minus Moss last-10 energy: `+0.0839746704/site`.
- Decision: **stage-1 gate not passed; continue to the next isolated reason**.

This is one seed and uses correlated training-batch rows. No independent
post-checkpoint evaluation or significance test was performed.
