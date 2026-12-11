# ONNX model intake

The intake layer is a read-only trust boundary between a user-supplied model and later
quantization stages. It must never optimize, rewrite, or overwrite the source artifact.

## Captured provenance

- SHA-256 and byte size of the primary ONNX file.
- ONNX IR version and opset imports.
- Producer metadata and graph name.
- Graph node count and deterministic operator histogram.
- Non-initializer graph inputs and declared graph outputs, including element types and
  static, symbolic, or unknown dimensions.
- SHA-256 and size for external tensor-data files.

## Safety and failure behavior

- The input must be an existing .onnx regular file.
- ONNX's checker runs before metadata extraction by default.
- External tensor paths are resolved relative to the model directory; path traversal
  outside that directory and missing payloads are rejected.
- Errors are surfaced as ModelIntakeError with actionable context.
- The source model is never modified.

## Known limitations

This is structural validation, not semantic validation of model correctness. It does
not prove that operators are supported by a particular execution provider, that dynamic
shapes are valid for a target workload, or that inference outputs are numerically sound.
Those checks belong to execution-provider compatibility and paired-evaluation stages.
