# Evaluation status

Both models completed all ten requested GPU training updates and wrote their
complete training CSVs and logs.

The two 10,000-sample final evaluations were stopped and discarded on explicit
user instruction before either evaluation completed. Consequently:

- no final-evaluation energy or uncertainty is reported;
- no `evaluation.csv` or `result.json` is claimed;
- the original runner had not yet reached its post-evaluation checkpoint write,
  so no training checkpoint exists for these two runs;
- the energy figure uses only the recorded 100-sample training means.
