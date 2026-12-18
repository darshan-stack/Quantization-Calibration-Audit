# Model and dataset compatibility preflight

QCA's current task evaluator is deliberately scoped to single-input image
classification. Run a model contract preflight before a full PTQ experiment:

~~~bash
qca validate-model path/to/audit.yaml
~~~

The command reads the model, dataset manifest and preprocessing settings from the
YAML file. It verifies:

- exactly one model input and one model output;
- a float32 rank-4 image input compatible with the configured NCHW or NHWC layout;
- fixed channel and spatial dimensions against the configured preprocessing size;
- a rank-2 classifier output with a fixed class count;
- at least one calibration sample and at least one sample in the selected
  validation or test split;
- integer class-index labels within the model output range;
- dataset path integrity, duplicate paths and cross-split content leakage.

Dynamic batch and spatial dimensions are accepted. Fixed dimensions are checked.
The report also lists observed and unobserved class indices. An unobserved class
is a coverage warning, not an automatic failure.

This preflight cannot verify semantic class-name ordering. The label indices in
the manifest must match the model's training/export class order, and the
preprocessing configuration must match the model's documented training pipeline.
It does not make a detection or segmentation model compatible with the
classification evaluator. Those tasks need their own postprocessing, metrics,
matching rules and dataset contracts.

A successful preflight is an input-compatibility result, not a quantization
quality result or deployment approval.
