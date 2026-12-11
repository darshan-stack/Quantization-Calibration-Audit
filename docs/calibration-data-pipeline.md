# Deterministic calibration data pipeline

The calibration reader consumes the existing dataset manifest and only selects records
whose split is `calibration`. Validation and test records are never returned to ONNX
Runtime's calibration API.

## Image preprocessing contract

`ImagePreprocessing` makes model input semantics explicit:

- input tensor name
- fixed resize width and height
- NCHW or NHWC layout
- RGB or BGR channel order
- scale, per-channel mean and standard deviation
- interpolation method

The contract is immutable and has a SHA-256 fingerprint. The fingerprint belongs in
the run manifest so preprocessing changes cannot be mistaken for equivalent runs.
The implementation uses Pillow's deterministic resize operations and emits contiguous
float32 batches with batch size one.

## Reproducible selection

Calibration records are ordered by SHA-256 of `seed + sample_id`, then truncated to
the requested limit. Selection is independent of manifest ordering and Python's
process-randomized hash implementation. It is strictly restricted to the calibration
split.

## ONNX Runtime integration

`DeterministicCalibrationDataReader` implements the `get_next()` and `rewind()`
contract expected by ONNX Runtime static quantization. It can be iterated repeatedly
without changing sample order.

Before reader construction, the default behavior runs the dataset audit, including
missing-file checks, duplicate IDs, symlink/path escape checks, and cross-split
content-duplicate detection.

## Current limitations

- Image classification-style single-image inputs only; no detection letterboxing,
  multi-input models, dynamic batching, video, audio or tokenized inputs.
- No augmentation is applied during calibration.
- Resize is direct to the configured dimensions; it does not preserve aspect ratio.
- Dataset-level audit hashes all records, while calibration selection only yields a
  deterministic subset. Do not disable validation for untrusted manifests.
