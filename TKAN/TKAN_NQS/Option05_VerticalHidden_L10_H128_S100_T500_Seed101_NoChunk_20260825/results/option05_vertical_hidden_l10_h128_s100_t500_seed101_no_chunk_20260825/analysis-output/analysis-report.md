# Causal vertical-hidden ablation

The parameter-neutral vertical shortcut changed the parent last-10 energy by
`-0.0086337242/site` and differs from Moss by
`+0.0702384453/site`. Decision: **stage-1 gate not passed; continue to the next isolated reason**.

| Model | Parameters | Final E/site | Best E/site | Last-10 mean | Entropy proxy | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Moss | 60,344 | -0.6532379913 | -0.6597078705 | -0.6533686981 | 59.564 | 43.567 |
| Parent | 57,828 | -0.5669020844 | -0.5851843262 | -0.5744965286 | 43.803 | 93.339 |
| Vertical hidden | 57,828 | -0.5778691483 | -0.5925055695 | -0.5831302528 | 53.997 | 94.022 |

One seed and correlated training rows support descriptive screening only. No
independent post-checkpoint evaluation was performed.
