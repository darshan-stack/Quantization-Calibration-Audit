# YOLOv8 raw ONNX export contract

QCA's YOLOv8 adapter intentionally supports a narrow, explicit raw-detection
contract. It does not identify a model as YOLOv8 from its filename, graph
operators, tensor dimensions, or metadata. The export must be inspected and
its semantics verified before configuring an evaluation.

## Supported model interface

The end-to-end detection runner expects:

| Interface | Contract |
|---|---|
| Inputs | One float32 rank-4 image tensor |
| Input layout | Explicitly configured as NCHW or NHWC |
| Batch | Runner submits batch size 1; symbolic batch dimensions are accepted when the model can execute batch 1 |
| Outputs | One float32 rank-3 raw detection tensor |
| Output layout | Explicitly configured as BCN or BNC |
| Coordinates | `cx, cy, width, height` in resized model-input pixels |
| Scores | One post-sigmoid class score per class, in [0, 1] |
| Objectness | No separate objectness channel |
| Class mapping | Caller-provided category IDs in exact model class-channel order |

For C classes and N candidate predictions, the supported raw output shapes are:

- BCN: `[1, 4 + C, N]`
- BNC: `[1, N, 4 + C]`

The four box channels are center-x, center-y, width and height. They are
converted to corner coordinates, mapped through the inverse preprocessing
transform, clipped to the original image, and passed to class-aware greedy
NMS. The decoder selects the highest class score for each candidate; there is
no objectness multiplication.

The lower-level decoder can also be called with a rank-2 tensor after removing
the batch dimension. The paired detection runner itself requires rank 3 and submits batch size
one. A symbolic/unknown batch dimension is accepted because inference is
performed with a batch of one; a fixed batch dimension must be compatible
with one.

## Export verification checklist

Before running QCA, inspect the exact ONNX artifact (for example with Netron
and ONNX model metadata) and record:

1. **Artifact identity:** SHA-256 of the exported ONNX file and the exporter /
   model version used to create it.
2. **Input signature:** number of inputs, input name, dtype, rank, layout and
   spatial dimensions. Confirm the configured input dimensions agree with any
   fixed model dimensions.
3. **Output signature:** number of outputs, output name, dtype, rank and exact
   tensor layout. Determine whether the candidate dimension is the final axis
   (BCN) or middle axis (BNC); do not infer this from a guessed model family.
4. **Prediction semantics:** verify the first four channels are cxcywh in
   model-input pixel units, and the remaining C channels are class scores
   already in [0, 1]. Confirm there is no objectness channel.
5. **Class mapping:** verify the number and order of class channels against
   the model's class-name metadata. Supply COCO category IDs in that same
   order; the IDs need not be contiguous.
6. **Preprocessing:** reproduce the export's expected color order, scale,
   mean/std, interpolation and resize policy. For letterbox, use the same
   padding value and transform convention.
7. **Postprocessing:** ensure the output is raw candidates rather than an
   already-NMS-filtered end-to-end output. Record any export-time confidence
   or NMS behavior and avoid applying a second, incompatible postprocessor.

A tensor shape alone is not sufficient evidence for any of the semantic items
above. Keep the export settings and model-class mapping with the experiment so
that FP32 and INT8 artifacts can be shown to implement equivalent semantics.

## Decoder behavior

- Layout must be explicitly declared as `BCN` or `BNC`.
- The category ID list must be non-empty, unique and aligned to class-channel
  order.
- Class scores must be finite and in [0, 1]. Logits are rejected; QCA does not
  apply sigmoid automatically.
- Width and height must be positive. Invalid/non-finite coordinates are
  rejected.
- Boxes are transformed back to original-image coordinates, clipped to image
  bounds, and fully out-of-frame / zero-area boxes are discarded.
- Greedy NMS is class-aware, sorts by descending score, preserves original
  candidate order for equal scores, and applies a global maximum-detections
  cap.

## Unsupported exports

The current adapter does not support:

- YOLOv5-style outputs with a separate objectness channel.
- End-to-end exports that include NMS or return final detections in a different
  schema.
- Segmentation, pose/keypoint, oriented/rotated-box or other task-specific
  heads.
- Multiple model inputs or outputs, runtime batches larger than 1, or a fixed
  model batch dimension incompatible with batch size 1.
- Raw logits, normalized-coordinate boxes, or box encodings other than cxcywh
  in model-input pixel coordinates.

Do not reshape, transpose, strip channels or apply activation functions merely
to make an unsupported output fit. Add a distinct adapter and reference tests
when a new export family needs support.

## Related documentation

- [YOLOv8 ONNX detection runner](yolov8-onnx-detection-runner.md)
- [Detection preprocessing contract](detector-preprocessing.md)
- [Detection metrics and limitations](detection-metrics.md)
