"""Native OpenVINO CPU integration test against a generated ONNX fixture."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

from qca.fixtures import ensure_classifier_fixture
from qca.runtime_adapters import OpenVINOAdapter, RuntimeSessionConfig


def test_native_openvino_executes_qca_onnx_classifier(tmp_path: Path) -> None:
    """Compile and execute a real ONNX graph with the installed OpenVINO runtime."""
    try:
        importlib.import_module("openvino")
    except ImportError:
        pytest.skip("Install the OpenVINO extra to run native integration coverage.")

    model_path = ensure_classifier_fixture(cache_dir=tmp_path / "fixtures")
    adapter = OpenVINOAdapter()
    assert "CPUExecutionProvider" in adapter.available_providers
    session = adapter.create_session(
        model_path, RuntimeSessionConfig(provider="CPUExecutionProvider")
    )
    try:
        assert session.runtime_name == "openvino"
        assert session.inputs[0].name == "images"
        assert session.inputs[0].shape == (1, 3, 8, 8)
        assert session.outputs[0].name == "scores"
        assert session.outputs[0].shape == (1, 2)
        outputs = session.run(
            ["scores"], {"images": np.ones((1, 3, 8, 8), dtype=np.float32)}
        )
        assert len(outputs) == 1
        assert outputs[0].shape == (1, 2)
        assert np.isfinite(outputs[0]).all()
    finally:
        session.close()
