# Start failure

The 500-step run was not started. On 2026-08-26, the runner failed during
module import, before GPU configuration, model construction, protocol writing,
or step 1:

```text
ImportError: cannot import name 'ScaledProbabilityHeadInitNQS' from partially
initialized module 'init_models' (most likely due to a circular import)
```

The circular dependency was between the local runner-facing `init_models.py`
and `boundary_hidden_model.py`, which attempted to import the immutable parent
class through the same unqualified module name. No `results/` directory,
training CSV, checkpoint, or energy result was created by this failed attempt.

The launch defect was subsequently repaired by loading the immutable parent
under a unique module name. A clean-process import/CLI regression test and the
full focused suite passed before the arm was relaunched. The completed scientific
result is stored under `results/`; this document remains the operational record
of the original pre-step-1 failure.
