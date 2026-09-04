# Provenance record

> **Current-state correction (2026-09-05):** this record preserves the original
> import audit, but the live `tkan/tkan.py` is now the corrected derivative with
> SHA-256
> `91117202c836552eb6393f56e6c496d42b0ec492e1cc1c3770e642de47516316`.
> Its multi-branch stack is transposed to batch-major layout before flattening.
> The older `8e82d565...` byte-identity conclusion below is historical.

Checked on 2026-08-15.

## TKAN model

- Paper: Genet and Inzirillo, *TKAN: Temporal Kolmogorov-Arnold Networks*,
  arXiv:2405.07344v4.
- Paper-linked repository: <https://github.com/remigenet/TKAN>
- Pinned repository commit:
  `600e133de48428c9c21d40c8eb883dce03d1ad90`
- PyPI release: <https://pypi.org/project/tkan/0.4.3/>
- Downloaded wheel SHA-256:
  `c35be624a1b2f0e23e445906ce5553674702a659e1230ca116b4ab3647d1207e`
- `tkan/tkan.py` SHA-256:
  `8e82d5655eb709e2b354c45ebc81f3c26d0f7a7a4a2bed486a6f7c0cf5ceaed5`
- Result: the GitHub file, PyPI wheel file, and this local file are
  byte-identical.
- Upstream license: CC BY-NC-SA 4.0; the complete text is in `LICENCE`.

## KAN dependency

- Authors' repository: <https://github.com/remigenet/keras_efficient_kan>
- Pinned repository commit:
  `64c2f5b9860141360ec7dcefa0a27f9450022a2b`
- PyPI release: `keras-efficient-kan==0.1.10`
- Downloaded wheel SHA-256:
  `745821a4b51b3fc9516847843f535482e32dba678b7cb4092d37debfd9d1f760`
- The package implements an efficient-KAN-style B-spline `KANLinear`; it is
  not the original `pykan` implementation.
- Upstream license: CC BY-NC-SA 4.0.

## Runtime choice

The upstream package requires Keras and `keras_efficient_kan` but leaves the
Keras backend to the user. This project pins `tensorflow[and-cuda]==2.21.0`,
including the official CUDA 12, cuDNN, and NCCL Python wheels. The host has two
RTX 4090 D GPUs and driver 580.126.16. TensorFlow computation was verified on
both devices. TensorFlow also avoids treating the known JAX/Torch
candidate-state discrepancy as equivalent behavior.
