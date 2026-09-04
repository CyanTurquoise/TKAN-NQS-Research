# Late learning-rate halving

The best 0.12x-initialized periodic TKAN reaches its low-energy basin before the
last hundred calls but remains noisy at constant learning rate. Original TKAN
training uses a plateau callback that halves the learning rate. These arms adapt
that workflow deterministically: one half after call 350 or 400, without resetting
Adam or changing the 500-call budget. This is an optimizer-schedule ablation; it
no longer has a constant 5e-4 rate for every call and is reported as such.
