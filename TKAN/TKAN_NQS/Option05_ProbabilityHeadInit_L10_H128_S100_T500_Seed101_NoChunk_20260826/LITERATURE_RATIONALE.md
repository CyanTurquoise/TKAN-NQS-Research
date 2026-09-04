# Literature rationale: probability-head initialization scale

The best TKAN begins with sampled entropy proxy near 60.1 nats, whereas bare Moss
begins near the 100-spin uniform maximum (69.1 nats). Jreissaty et al.
([arXiv:2509.12365](https://arxiv.org/abs/2509.12365)) connect RNN output scale,
initial entanglement, and VMC convergence. Szabo-Castelnovo also begin phase
learning from uniform amplitudes.

These siblings change only the initialized Dense probability kernel: exactly zero
for uniform conditionals, or 0.1 times the seeded Glorot kernel. All recurrent and
phase weights are identical to the best periodic model, and the full parameter
count remains 60,475. The two scale choices are TKAN hypotheses, not paper values.
