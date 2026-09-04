# Literature rationale: direction-scaled vertical hidden

The verified multidimensional-RNN literature uses distinct learned transformations
for different causal spatial directions. Graves et al. (arXiv:0705.2011),
Hibat-Allah et al. (PRR 2, 023358), and Moss et al. (arXiv:2502.17144) therefore
identify a limitation of the successful fixed shortcut: it forces the chain and
vertical paths to have identical unit strength.

A full second `128 x 384` recurrent matrix would nearly double the model and break
the capacity-controlled comparison. This arm instead learns a diagonal direction
scale:

```text
h_mix = h_chain + alpha * h_up,   alpha in R^128
```

`alpha` starts at one, reproducing the fixed vertical-hidden arm exactly before
training, and adds only 128 parameters. The existing recurrent matrix, cell,
branches, heads, and no-Marshall full-batch workflow remain unchanged. This is a
low-capacity approximation to directional recurrence, not a full MDRNN.
