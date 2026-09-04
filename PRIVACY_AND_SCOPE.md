# Privacy and publication scope

This repository is a privacy-filtered, private GitHub handoff. It is not a
byte-for-byte backup of the working directory.

## Visibility requirement

- Keep the GitHub repository **private**.
- Do not enable GitHub Pages, public releases, or public forks.
- Grant access only to explicitly authorized accounts.
- A GPT Pro model can open the repository only through a GitHub connection that
  is authorized for this private repository.

## Included

- model, NQS wrapper, Hamiltonian, trainer, runner, and analysis source;
- experiment READMEs, protocol files, tests, and provenance records;
- individual `training.csv`, `result.json`, evaluation summaries, and compact
  aggregate tables;
- authoritative Markdown analysis reports;
- four paper-search summaries, query plans, screening tables, and bibliography
  exports;
- the complete GPT Pro project handoff.

## Intentionally excluded

- `TKAN/Env`, `Fourier_TKAN/Fourier`, virtual environments, and caches;
- nested `.git` directories and local editor/agent configuration;
- checkpoints, TensorFlow/PyTorch weight shards, NPY/NPZ/PKL arrays;
- raw logs, temporary files, watcher state, and TensorBoard data;
- generated PNG/SVG/PDF/TIFF figures and locally stored paper PDFs;
- raw paper-search API responses, classification batches, and large generated
  HTML reports;
- redundant combined training tables when the individual trajectories and
  compact aggregate summaries are already present;
- the dirty local AR-KAN checkout. Its official upstream repository is linked
  in `references/README.md` instead.

## Sanitization

The publication copy replaces local absolute home paths with neutral
`/path/to/...` placeholders and replaces notification email addresses with
non-address labels. This protects local identity and machine layout. These
privacy-only changes mean some historical launch-command examples require local
path configuration before execution.

The scientific numbers, model equations, individual training curves, protocol
settings, and source logic were not intentionally changed by sanitization.
Text files were normalized to LF line endings with trailing whitespace removed.
Consequently, historical SHA-256 values recorded inside experiment metadata
refer to the original working copies; use `PUBLISH_MANIFEST.csv` for hashes of
the privacy-filtered GitHub copies.

`PUBLISH_MANIFEST.csv` records the repository path, artifact type, byte size,
and SHA-256 checksum of every retained file except the manifest itself.

## Evidence boundary

Most experiments have one independent training seed. A training-tail standard
deviation or fixed-checkpoint Monte Carlo error is not across-seed uncertainty.
The full handoff marks smoke, partial, failed, superseded, completed, and
proposed work separately.

## Checkpoints

Trained checkpoints are intentionally not committed. They are numerous and
large, and most exploratory arms are not validated final models. If a named
checkpoint is later needed, add it only after an explicit selection, checksum,
restoration test, storage review, and private Git LFS or private-release plan.

## Pre-push validation snapshot

The curated tree passed the following checks before its first commit:

- zero retained absolute home-directory paths or local username strings;
- zero literal email addresses;
- zero matches for common GitHub/OpenAI/AWS/Slack token or private-key patterns;
- zero nested `.git` directories or symbolic links;
- zero retained checkpoint, NPY/NPZ/PKL, PDF, image, HTML, or log files;
- zero files larger than 10 MiB;
- 890 Python files parsed successfully with `ast.parse`;
- 638 JSON files parsed successfully;
- 20 shell scripts passed syntax parsing;
- all 58 local links in the root README resolved inside the curated tree.

These checks reduce accidental disclosure risk; they are not a guarantee that
future commits are safe. Repeat them before each push.
