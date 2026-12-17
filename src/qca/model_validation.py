"""Preflight validation for the initial ONNX image-classification evaluator."""

from __future__ import annotations

from typing import Any

from qca.calibration import ImagePreprocessing
from qca.datasets import DatasetManifest
from qca.onnx_intake import ModelManifest


class ModelContractError(ValueError):
    """Raised when an ONNX model and dataset do not match QCA's evaluator contract."""


def _fixed_dimension(value: int | str | None) -> int | None:
    return value if isinstance(value, int) and value > 0 else None


def validate_classifier_contract(
    model: ModelManifest,
    manifest: DatasetManifest,
    preprocessing: ImagePreprocessing,
    *,
    evaluation_split: str = "validation",
) -> dict[str, Any]:
    """Validate model I/O, preprocessing and class-index labels before a costly audit.

    QCA's current evaluator supports one float32 image tensor in NCHW/NHWC layout
    and one rank-2 [batch, classes] classifier output. Dynamic batch/spatial
    dimensions are allowed; fixed dimensions must match the preprocessing contract.
    """
    if evaluation_split not in {"validation", "test"}:
        raise ModelContractError("evaluation_split must be validation or test")
    if len(model.inputs) != 1:
        raise ModelContractError(
            f"Classifier evaluator requires exactly one input; model has {len(model.inputs)}"
        )
    if len(model.outputs) != 1:
        raise ModelContractError(
            f"Classifier evaluator requires exactly one output; model has {len(model.outputs)}"
        )

    input_port = model.inputs[0]
    if input_port.name != preprocessing.input_name:
        raise ModelContractError(
            f"Preprocessing input_name {preprocessing.input_name!r} does not match "
            f"model input {input_port.name!r}"
        )
    if input_port.element_type != "FLOAT":
        raise ModelContractError(
            f"Image preprocessing emits float32, but model input type is {input_port.element_type}"
        )
    if len(input_port.shape) != 4:
        raise ModelContractError(
            f"Image classifier input must have rank 4; got shape {input_port.shape}"
        )

    channel_axis = 1 if preprocessing.layout == "NCHW" else 3
    height_axis, width_axis = ((2, 3) if preprocessing.layout == "NCHW" else (1, 2))
    expected_channels = _fixed_dimension(input_port.shape[channel_axis])
    expected_height = _fixed_dimension(input_port.shape[height_axis])
    expected_width = _fixed_dimension(input_port.shape[width_axis])
    if expected_channels is not None and expected_channels != 3:
        raise ModelContractError(
            f"Image classifier expects {expected_channels} channels; QCA preprocessing emits 3"
        )
    if expected_height is not None and expected_height != preprocessing.height:
        raise ModelContractError(
            f"Preprocessing height {preprocessing.height} does not match model height "
            f"{expected_height}"
        )
    if expected_width is not None and expected_width != preprocessing.width:
        raise ModelContractError(
            f"Preprocessing width {preprocessing.width} does not match model width "
            f"{expected_width}"
        )

    output_port = model.outputs[0]
    if len(output_port.shape) != 2:
        raise ModelContractError(
            f"Classifier output must have rank 2 [batch, classes]; got {output_port.shape}"
        )
    class_count = _fixed_dimension(output_port.shape[1])
    if class_count is None or class_count < 2:
        raise ModelContractError(
            "Classifier output must declare a fixed class dimension of at least 2"
        )

    calibration = [sample for sample in manifest.samples if sample.split == "calibration"]
    evaluation = [
        sample for sample in manifest.samples if sample.split == evaluation_split
    ]
    if not calibration:
        raise ModelContractError("Dataset manifest has no calibration samples")
    if not evaluation:
        raise ModelContractError(f"Dataset manifest has no {evaluation_split} samples")

    labels: set[int] = set()
    for sample in evaluation:
        if sample.label is None:
            raise ModelContractError(
                f"Evaluation sample {sample.sample_id!r} has no class-index label"
            )
        try:
            label = int(sample.label)
        except (TypeError, ValueError) as exc:
            raise ModelContractError(
                f"Evaluation label {sample.label!r} for sample {sample.sample_id!r} "
                "is not an integer class index"
            ) from exc
        if not 0 <= label < class_count:
            raise ModelContractError(
                f"Class index {label} for sample {sample.sample_id!r} is outside "
                f"model output range [0, {class_count - 1}]"
            )
        labels.add(label)

    return {
        "status": "compatible",
        "task": "single_input_image_classification",
        "model_sha256": model.model_sha256,
        "input": {
            "name": input_port.name,
            "dtype": input_port.element_type,
            "shape": input_port.shape,
            "layout": preprocessing.layout,
            "height": preprocessing.height,
            "width": preprocessing.width,
            "color_order": preprocessing.color_order,
        },
        "output": {
            "name": output_port.name,
            "shape": output_port.shape,
            "class_count": class_count,
        },
        "dataset": {
            "name": manifest.dataset_name,
            "calibration_samples": len(calibration),
            "evaluation_split": evaluation_split,
            "evaluation_samples": len(evaluation),
            "observed_class_indices": sorted(labels),
            "unobserved_class_indices": sorted(set(range(class_count)) - labels),
        },
        "limitations": [
            (
                "This preflight verifies tensor and label compatibility, not semantic "
                "class-name ordering."
            ),
            (
                "Preprocessing values must still match the model's documented "
                "training/export pipeline."
            ),
            (
                "Only image classification is supported by the current evaluator; "
                "detection and segmentation require task-specific evaluators."
            ),
        ],
    }
