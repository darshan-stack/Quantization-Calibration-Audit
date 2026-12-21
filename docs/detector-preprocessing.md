# Detection preprocessing contract

QCA's YOLOv8 raw-output evaluator uses an immutable
`DetectionPreprocessingContract` to make image preparation explicit and
reproducible. The contract records input width and height, NCHW/NHWC layout,
RGB/BGR channel order, scale, per-channel mean and standard deviation,
interpolation, resize mode, letterbox padding value and augmentation policy.

## Supported resize policies

- `stretch`: resize directly to the requested input dimensions. Horizontal
  and vertical scales are tracked independently for box-coordinate recovery.
- `letterbox`: preserve aspect ratio, resize to fit, and pad symmetrically
  using the declared integer pad value. The inverse transform is passed to
  the YOLOv8 decoder so predictions are mapped back to original image space.

The contract fingerprint is a SHA-256 digest of canonical JSON containing all
effective preprocessing choices. It is emitted in the detection report and is
used by paired FP32/INT8 evaluation to verify identical preprocessing.

## Augmentation policy

Evaluation accepts only `augmentation_policy: none`. Random crops, flips,
color jitter, mosaic, mixup and test-time augmentation are not silently
applied. Training-time augmentation and test-time augmentation have different
semantics and need their own explicit contracts and reference fixtures before
they can be supported safely.

## Example

```python
from qca.detector_adapters.preprocessing import DetectionPreprocessingContract

contract = DetectionPreprocessingContract(
    width=640,
    height=640,
    layout="NCHW",
    color_order="RGB",
    scale=1 / 255,
    interpolation="bilinear",
    resize_mode="letterbox",
    pad_value=114,
    augmentation_policy="none",
)
tensor, scale_x, scale_y, pad_x, pad_y = contract.preprocess("frame.jpg")
print(contract.fingerprint)
```

This contract describes preprocessing behavior; it does not infer the
preprocessing expected by an arbitrary model export. The selected values must
still be checked against the exact detector export and its training recipe.
