# YOLOv8 raw ONNX output adapter

The first detector adapter supports one narrow export contract: raw YOLOv8
detection output with batch size one and an explicitly declared BCN
([1, 4+C, N]) or BNC ([1, N, 4+C]) layout. Four channels are cx, cy, width,
height in model-input pixels; remaining channels are post-sigmoid class scores.
There is no separate objectness channel in this contract.

The adapter maps model class indices through the caller-supplied category_ids,
inverts the declared resize/letterbox transform, clips boxes to original-image
bounds, and applies deterministic class-aware greedy NMS.

## Strict limitations

- Not a generic YOLO decoder: no YOLOv5 objectness, end-to-end/NMS exports,
  segmentation, pose, oriented boxes, dynamic batches or multiple outputs.
- Layout, class order, activation and preprocessing must be verified against
  the exact ONNX export; none are guessed.
- Expects cxcywh pixel coordinates and post-sigmoid scores in [0, 1].
- The caller supplies actual scale_x, scale_y, pad_x and pad_y for letterbox
  inversion, and must ensure category_ids match model class-channel order.
- No ONNX Runtime session or image preprocessing is executed by this module.
