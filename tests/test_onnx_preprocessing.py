from __future__ import annotations

import json
import sys

import pytest

from qca.cli import main
from qca.onnx_preprocessing import PreprocessingError, preprocess_onnx_model

onnx = pytest.importorskip("onnx")
TensorProto = onnx.TensorProto
helper = onnx.helper


def _write_model(path):
    x = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 3])
    y = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 2])
    weight = helper.make_tensor("weight", TensorProto.FLOAT, [3, 2], [0.1] * 6)
    bias = helper.make_tensor("bias", TensorProto.FLOAT, [2], [0.0] * 2)
    node = helper.make_node("Gemm", ["features", "weight", "bias"], ["scores"])
    graph = helper.make_graph([node], "preprocess-fixture", [x], [y], [weight, bias])
    model = helper.make_model(
        graph,
        producer_name="qca-tests",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    # Keep the fixture within the IR range supported by the pinned ORT CI wheel.
    model.ir_version = 10
    onnx.save(model, path)


def test_preprocessing_writes_derived_artifacts_and_preserves_source(tmp_path):
    source = tmp_path / "model.onnx"
    output = tmp_path / "derived"
    _write_model(source)
    source_bytes = source.read_bytes()

    result = preprocess_onnx_model(source, output)

    assert source.read_bytes() == source_bytes
    assert (output / "model.shape-inferred.onnx").is_file()
    assert (output / "model.ort-optimized.onnx").is_file()
    assert (output / "preprocessing.json").is_file()
    assert result["source"]["sha256"]
    assert result["artifacts"]["shape_inferred"]["sha256"]
    assert result["artifacts"]["ort_optimized"]["sha256"]
    assert result["runtime"]["requested_provider"] == "CPUExecutionProvider"
    assert result["graph_diff"]["source_to_shape_inferred_node_delta"] == 0
    # Numerical equivalence verification
    assert "numerical_equivalence" in result
    assert result["numerical_equivalence"]["shape_inferred"]["status"] == "passed"
    assert result["numerical_equivalence"]["ort_optimized"]["status"] == "passed"
    assert result["numerical_equivalence"]["shape_inferred"]["mismatched_pairs"] == 0
    assert result["numerical_equivalence"]["ort_optimized"]["mismatched_pairs"] == 0


def test_preprocessing_refuses_to_overwrite_existing_artifact(tmp_path):
    source = tmp_path / "model.onnx"
    output = tmp_path / "derived"
    _write_model(source)
    output.mkdir()
    (output / "model.shape-inferred.onnx").write_bytes(b"keep-me")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        preprocess_onnx_model(source, output)

    assert (output / "model.shape-inferred.onnx").read_bytes() == b"keep-me"


def test_preprocessing_rejects_output_directory_containing_source(tmp_path):
    source = tmp_path / "model.onnx"
    _write_model(source)

    with pytest.raises(PreprocessingError, match="must not contain"):
        preprocess_onnx_model(source, tmp_path)


def test_preprocess_cli_emits_machine_readable_report(tmp_path, monkeypatch, capsys):
    source = tmp_path / "model.onnx"
    output = tmp_path / "derived"
    _write_model(source)
    monkeypatch.setattr(
        sys,
        "argv",
        ["qca", "preprocess-model", str(source), "--output-dir", str(output)],
    )

    main()

    result = json.loads(capsys.readouterr().out)
    assert result["source"]["sha256"]
    assert result["artifacts"]["ort_optimized"]["path"].endswith(
        "model.ort-optimized.onnx"
    )
