# ONNX Runtime execution profiling

QCA can optionally collect ONNX Runtime profiling traces for the FP32 source model
and INT8 candidate during the same audit.

## Enable it

Add this to the audit YAML:

```yaml
enable_runtime_profiling: true
```

When enabled, QCA writes separate profile traces under the run directory:

- `runtime-profiles/fp32_*.json`
- `runtime-profiles/int8_*.json`

The JSON report records a compact summary under
`diagnostics.runtime_profiling`: node-event count, observed execution-provider
node counts, operator node counts, and aggregated provider node-event duration.
The raw traces are retained for deeper investigation. The report also includes\n`diagnostics.runtime_intelligence`, which compares FP32 and INT8 provider node-event\ncounts, provider additions/removals, CPU node-event deltas, and provider/operator\ntrace-duration deltas when both traces are available. It separately records FP32/INT8\nmodel-only `session.run` mean and percentile latency changes.

## How to interpret it

- Provider counts are derived from ONNX Runtime trace events, not inferred from
  the requested provider list.
- Operator counts describe the operators represented in those trace events.
- Provider durations sum ONNX Runtime node-event durations and may not equal
  wall-clock session latency because events can overlap or include runtime
  scheduling effects.
- Profiling itself adds overhead. Do not compare profiled latency against
  unprofiled runs as if they were controlled benchmark measurements.
- These traces do not measure GPU utilization, thermal behavior, memory
  bandwidth, or application end-to-end latency. Accelerator memory and power are
  reported separately under `runtime_profile.<phase>.accelerator` when a
  CUDA-class provider is requested and `pynvml` (`qca[accelerator]`) is
  installed. CPU runs report `not_applicable`; missing NVML reports `unavailable`.
- An observed provider assignment is not a guarantee of a particular hardware
  kernel implementation or an INT8-optimized kernel.

Keep normal benchmark runs unprofiled when collecting latency baselines. Use
profiling as a separate diagnostic pass on the intended deployment host and
execution provider.
