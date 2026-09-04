# Option 5 without local-energy chunking

This isolated folder imports the exact frozen option-5 H128 model and compares its
former chunked L10 run with a new full-batch implementation. The new runtime sends
all 100 sampled configurations and all 200 square-lattice bonds through one local-
energy call, producing 20,000 connected configurations in one model-scoring batch.

Locked settings:

- periodic square Heisenberg L=10;
- option 5, H128, five shallow SineKAN branches, A4/D8, G8;
- 57,828 trainable parameters;
- 100 samples/update, 200 updates, Adam `5e-4`, seed 101;
- no final evaluation;
- no retry, resume, fallback, or automatic memory response.

The source seven-option experiment and all of its results remain untouched. The
comparison is descriptive because there is one stochastic run per implementation.

Run:

```sh
sh scripts/run_no_chunk.sh
```
