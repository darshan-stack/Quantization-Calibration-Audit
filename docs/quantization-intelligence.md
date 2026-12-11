# Quantization intelligence diagnostics

QCA now attaches graph-level diagnostics to each audit report under
`diagnostics.quantization_intelligence`.

## Included diagnostics

- Source-model weight initializer distributions for Conv, ConvTranspose, Gemm and
  MatMul weight inputs: shape, dtype, finite-value count, min/max, mean, standard
  deviation, absolute maximum, zero fraction and p01/p50/p99.
- Quantized graph operator counts, including QuantizeLinear, DequantizeLinear
  and QLinear operators.
- Q/DQ parameter records for quantized initializer tensors: tensor shape and dtype,
  scale count/range, zero-point range, axis and recognized weight consumers.
- A graph-adjacency estimate of compute operators connected to Q/DQ outputs.

The HTML report includes the same diagnostic payload in its detailed measurements.

## Interpretation constraints

These diagnostics inspect the serialized ONNX graphs. They do not claim:

- that a particular execution provider dispatches an operator to an INT8 kernel;
- that Q/DQ-adjacent operators are accelerated on the target hardware;
- that weight statistics describe activation distributions;
- that a layer caused a measured end-to-end accuracy regression;
- that scale/zero-point statistics alone identify the layer with the highest
  accuracy sensitivity.

Per-layer accuracy sensitivity requires a separate experiment: capture paired
intermediate activations or perturb/dequantize selected layers under a controlled
evaluation set, then measure layer-wise output divergence and end-task metric
change. That experiment is deliberately not inferred from static graph metadata.

## Report location

Open an audit's `audit.json` and inspect:

```json
{
  "diagnostics": {
    "quantization_intelligence": {
      "operator_quantization_coverage": {},
      "source_weight_distributions": [],
      "qdq_parameters": []
    }
  }
}
```

The analysis is bounded to 200 source weight tensors by default. The report marks
truncation when the configured limit is reached. If graph analysis cannot be
completed, the core audit still completes and records an explicit diagnostic error.
