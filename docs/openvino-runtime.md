# OpenVINO inference runtime

QCA includes an optional OpenVINO inference adapter for a narrow CPU execution
vertical slice. It implements the shared runtime session contract; it does not
provide quantization, replace the ONNX Runtime PTQ adapter, or claim support for
every OpenVINO device or model operation.

## Install

```bash
pip install -e '.[openvino]'
```

## Current contract

- CPU is the default device and is exposed through the compatibility provider
  name `CPUExecutionProvider`.
- Input/output names, partial shapes and element types are normalized into QCA
  metadata.
- Inference is synchronous and uses OpenVINO infer requests.
- Optional intra-op thread count is passed as `INFERENCE_NUM_THREADS`.
- Inter-op thread configuration and the ORT-specific profile output option are
  explicitly rejected rather than silently ignored.
- Runtime profiling and ORT trace interpretation are not supported by this
  adapter. No OpenVINO node-placement or accelerator metrics are inferred.

## Native integration coverage

The native integration test generates QCA's deterministic ONNX classifier
fixture, compiles it with the installed OpenVINO CPU plugin, checks input/output
metadata, executes inference and verifies finite output values. The dedicated
`openvino-native` CI job installs the optional OpenVINO extra and runs this test
against the real package. Fake-runtime tests remain useful for deterministic
error-path coverage.

This validates one fixture and CPU execution path only. Actual model/operator
compatibility must still be verified for each model and device; this is not a
hardware performance benchmark or a claim of full runtime parity.
