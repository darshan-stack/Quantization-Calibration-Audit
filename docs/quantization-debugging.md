# Quantization-loss debugging

QCA delegates intermediate tensor instrumentation and collection to the public
ONNX Runtime quantization debugging utilities in
`onnxruntime.quantization.qdq_loss_debug`.

Aggregate paired evaluation tells us **whether** the INT8 model regressed.
Intermediate activation comparison helps investigate **where** the FP32 and
quantized graphs begin to diverge.

## Upstream integration

ONNX Runtime provides helpers to add eligible intermediate tensors as model
outputs, collect activations by running augmented graphs with a calibration reader,
and match corresponding FP32 and quantized tensors. QCA consumes those APIs rather
than maintaining a fork of ORT graph instrumentation.

The ONNX Runtime guide notes that quantization is lossy and intermediate tensor
comparison can help identify where divergence occurs. It also warns that graph
optimization can make tensor matching harder; keep preprocessing/optimization
separate from quantization while diagnosing quality loss.

## CLI

Prepare instrumented model artifacts:

```bash
qca debug-quantization model.fp32.onnx model.int8.onnx --output-dir runs/debug
```

This command prepares instrumented models only. It does not claim measured
activation differences because CLI input manifests are not yet wired into this
diagnostic subcommand.

For measured comparisons, use the Python API with a rewindable calibration reader:

```python
from qca.quantization_debug import debug_quantization_loss

result = debug_quantization_loss(
    "model.fp32.onnx",
    "model.int8.onnx",
    "runs/debug",
    reader=calibration_reader,
    sample_limit=8,
)
```

The JSON report ranks matched tensor/sample comparisons by normalized RMSE and
includes maximum and mean absolute error. This diagnostic ranking is not itself
a pass/fail deployment policy.

## Enable measured activation ranking in a full audit

Set a positive calibration-sample count in the audit YAML:

```yaml
calibration_samples: 256
activation_debug_samples: 16
```

The audit builds a separate deterministic reader limited to the requested number
of calibration records. The report stores tensor-level normalized-RMSE rankings
under `diagnostics.activation_debug.layer_error_ranking`, including the producer
operator when tensor names map back to the FP32 graph. The same payload is included
in the HTML report's detailed measurements. The default value `0` disables this
additional collection cost.

The ranking indicates where intermediate numerical divergence is largest; it
does not prove that a layer caused the task-level accuracy drop. Use it to choose
layers for a follow-up controlled ablation or targeted recalibration experiment.

## Limitations

- Debugging uses calibration data only; it does not consume validation/test data.
- Tensor names may not match after graph rewrites or unsupported operator patterns.
- Activation error does not replace task-level accuracy, latency or target-device tests.
- Small intermediate errors do not independently establish deployment safety.

## Upstream references

- https://onnxruntime.ai/docs/performance/quantization.html
- https://github.com/microsoft/onnxruntime-inference-examples/tree/main/quantization/image_classification/cpu
