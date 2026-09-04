# QA notes

- Isolated package plus experiment tests: 14 passed.
- Training rows: 500 complete sequential rows plus header.
- Comparison rows: 500 complete paired rows plus header.
- Trainable parameters: 56,540 in both models.
- MLP trainables per branch: `[296, 296, 296, 296, 296]`.
- Shared tensor groups: 14, all with maximum absolute initialization error 0.
- Maximum training identity residual for `E_full - E_diag - E_off`:
  `9.328126908013032e-08/site`.
- Fresh mean identity residual for `E_full - E_diag - E_off`:
  `-1.280568540096283e-08/site`.
- Both training rewards are enabled: diagonal weight 1, off-diagonal weight 1.
- Gradient clipping, probability clipping, chunking, fallback, and repair: absent.
- Current source hashes match the recorded protocol.
- Checkpoint evaluation is marked complete and ran on the RTX 4090 D.
- Five figure families were visually inspected in 600-DPI PNG; PDF and SVG
  counterparts are present.
- No inferential test is reported because there is one independently trained
  seed per model.
