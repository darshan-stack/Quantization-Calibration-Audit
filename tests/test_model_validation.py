from __future__ import annotations

import pytest

from qca.calibration import ImagePreprocessing
from qca.datasets import DatasetManifest
from qca.model_validation import ModelContractError, validate_classifier_contract
from qca.onnx_intake import ModelManifest, TensorPort


def _model(
    *,
    input_shape: list[int | str | None] | None = None,
    output_shape: list[int | str | None] | None = None,
    input_type: str = "FLOAT",
) -> ModelManifest:
    return ModelManifest(
        model_path="/tmp/model.onnx",
        model_sha256="a" * 64,
        model_size_bytes=100,
        ir_version=9,
        opsets={"ai.onnx": 13},
        producer_name="test",
        producer_version="1",
        graph_name="classifier",
        node_count=1,
        operator_counts={"Gemm": 1},
        inputs=[
            TensorPort(
                name="images",
                element_type=input_type,
                shape=input_shape or [1, 3, 224, 224],
            )
        ],
        outputs=[
            TensorPort(
                name="scores",
                element_type="FLOAT",
                shape=output_shape or [1, 1000],
            )
        ],
    )


def _dataset(*, labels: list[str | None] | None = None) -> DatasetManifest:
    values = labels or ["0", "999"]
    return DatasetManifest(
        dataset_name="imagenet-validation-fixture",
        samples=[
            {
                "sample_id": "cal-1",
                "path": "cal/1.jpg",
                "split": "calibration",
            },
            *[
                {
                    "sample_id": f"val-{index}",
                    "path": f"val/{index}.jpg",
                    "split": "validation",
                    "label": label,
                }
                for index, label in enumerate(values)
            ],
        ],
    )


def _preprocessing(**overrides) -> ImagePreprocessing:
    values = {
        "input_name": "images",
        "height": 224,
        "width": 224,
        "layout": "NCHW",
        "color_order": "RGB",
    }
    values.update(overrides)
    return ImagePreprocessing.model_validate(values)


def test_validates_classifier_model_and_dataset_contract():
    result = validate_classifier_contract(
        _model(),
        _dataset(),
        _preprocessing(),
    )

    assert result["status"] == "compatible"
    assert result["output"]["class_count"] == 1000
    assert result["dataset"]["evaluation_samples"] == 2
    assert result["dataset"]["unobserved_class_indices"] == list(range(1, 999))


def test_supports_dynamic_batch_and_spatial_dimensions():
    result = validate_classifier_contract(
        _model(input_shape=["batch", 3, "height", "width"]),
        _dataset(),
        _preprocessing(),
    )

    assert result["status"] == "compatible"


@pytest.mark.parametrize(
    ("model", "preprocessing", "message"),
    [
        (_model(input_shape=[1, 3, 128, 128]), _preprocessing(), "height"),
        (_model(input_shape=[1, 1, 224, 224]), _preprocessing(), "channels"),
        (_model(input_type="FLOAT16"), _preprocessing(), "float32"),
        (_model(output_shape=[1, 1, 1000]), _preprocessing(), "rank 2"),
        (_model(output_shape=[1, "classes"]), _preprocessing(), "fixed class"),
        (_model(), _preprocessing(input_name="input"), "does not match"),
    ],
)
def test_rejects_incompatible_model_contract(model, preprocessing, message):
    with pytest.raises(ModelContractError, match=message):
        validate_classifier_contract(model, _dataset(), preprocessing)


def test_rejects_label_outside_model_class_range():
    with pytest.raises(ModelContractError, match="outside model output range"):
        validate_classifier_contract(
            _model(output_shape=[1, 10]),
            _dataset(labels=["0", "10"]),
            _preprocessing(),
        )


def test_rejects_non_integer_labels():
    with pytest.raises(ModelContractError, match="not an integer"):
        validate_classifier_contract(
            _model(),
            _dataset(labels=["cat"]),
            _preprocessing(),
        )


def test_rejects_missing_evaluation_labels():
    with pytest.raises(ModelContractError, match="has no class-index label"):
        validate_classifier_contract(
            _model(),
            _dataset(labels=[None]),
            _preprocessing(),
        )


def test_rejects_missing_calibration_split():
    manifest = DatasetManifest(
        dataset_name="missing-calibration",
        samples=[
            {
                "sample_id": "val-1",
                "path": "val/1.jpg",
                "split": "validation",
                "label": "0",
            }
        ],
    )
    with pytest.raises(ModelContractError, match="no calibration samples"):
        validate_classifier_contract(_model(), manifest, _preprocessing())
