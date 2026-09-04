# Excluded concurrent softmax SR attempt

This first full `softmax_sr` attempt was launched concurrently with
`softmax_minsr`. It received `SIGTERM` after writing 40 finite training rows
and before writing a checkpoint or `result.json`.

The directory is preserved as failure provenance and excluded from every
comparison. The completed `softmax_sr` arm was rerun alone from the same seed
and unchanged sources in the sibling `softmax_sr/` directory.
