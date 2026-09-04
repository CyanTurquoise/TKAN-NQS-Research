# QA notes

- Isolated experiment tests: 6 passed.
- Training rows: 500 complete sequential rows plus header.
- Comparison rows: 500 complete paired rows plus header.
- Step-1 sampled full energy: `0.01578074336051941/site`, exactly matching the
  saved full-H baseline value.
- Maximum training identity residual for `E_full - E_diag - E_off`:
  `1.7881393431923298e-08/site`.
- Fresh mean identity residual for `E_full - E_diag - E_off`:
  `9.313225746154785e-09/site`.
- Current model, NQS, physics, training, protocol, runner, evaluator, and analyzer
  hashes match the recorded protocol.
- Checkpoint evaluation is marked complete and used GPU-visible execution.
- Five figure families were visually inspected in their 600-DPI PNG form;
  vector PDF/SVG counterparts and labels are present.
- No inferential test is reported because there is one independently trained
  seed per objective.
