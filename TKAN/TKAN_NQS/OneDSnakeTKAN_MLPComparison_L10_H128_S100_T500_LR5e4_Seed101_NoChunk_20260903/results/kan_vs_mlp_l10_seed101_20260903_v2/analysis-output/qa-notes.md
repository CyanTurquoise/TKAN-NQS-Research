# QA notes

- Focused model/protocol tests: 11 passed.
- Training rows: 500 complete rows per arm plus header.
- Combined comparison rows: 500 complete rows plus header.
- Total trainables: `[51,250, 51,250]`.
- Active branch trainables: `[34, 34]`.
- Shared tensor groups: 12, all with maximum initialization error 0.
- Maximum training identity residual for `E_full-E_diag-E_off`:
  - native KAN: `9.536743164617612e-08/site`;
  - matched MLP: `6.19888305686267e-08/site`.
- Fresh mean component residual:
  - native KAN: `0.0/site`;
  - matched MLP: `3.725290298461914e-09/site`.
- Both diagonal and off-diagonal training weights are 1.
- Gradient clipping, probability clipping, chunking, fallback, retry, repair,
  and automatic substitution: absent.
- Current source hashes match both recorded protocols.
- Both checkpoint evaluations are complete and GPU-verified.
- Five figure families were inspected in 600-DPI PNG form; PDF/SVG counterparts
  and labels are present.
- The initial failed launch is quarantined separately and contains no training
  row or checkpoint.
- No inferential test is reported because there is one independent seed per arm.
