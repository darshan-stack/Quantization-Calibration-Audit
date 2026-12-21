"""OpenVINO adapter contract tests using a deterministic fake runtime."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from qca.runtime_adapters import OpenVINOAdapter, RuntimeSessionConfig, RuntimeSessionError


class _Dimension:
    is_dynamic = False

    def __init__(self, value):
        self.value = value

    def __int__(self):
        return self.value


class _Port:
    def __init__(self, name, shape):
        self._name = name
        self._shape = shape

    def get_names(self):
        return {self._name}

    def get_any_name(self):
        return self._name

    def get_partial_shape(self):
        return [_Dimension(value) for value in self._shape]

    def get_element_type(self):
        return SimpleNamespace(to_string=lambda: "f32")


class _Request:
    def __init__(self, output):
        self.output = output
        self.last_inputs = None

    def infer(self, feeds):
        self.last_inputs = feeds
        return {self.output: np.asarray([[0.2, 0.8]], dtype=np.float32)}


class _Compiled:
    def __init__(self):
        self.input = _Port("images", (1, 3, 8, 8))
        self.output = _Port("scores", (1, 2))
        self.inputs = [self.input]
        self.outputs = [self.output]
        self.request = _Request(self.output)

    def create_infer_request(self):
        return self.request


def _install_openvino(monkeypatch, *, devices=("CPU",), compile_error=None):
    compiled = _Compiled()
    captured = {}

    class _Core:
        available_devices = list(devices)

        def read_model(self, path):
            captured["model_path"] = path
            return "model"

        def compile_model(self, model, device, properties):
            captured["compile"] = (model, device, properties)
            if compile_error:
                raise RuntimeError(compile_error)
            return compiled

    ov = SimpleNamespace(__version__="test-openvino", Core=_Core)
    monkeypatch.setitem(sys.modules, "openvino", ov)
    return compiled, captured


def test_openvino_adapter_maps_metadata_and_runs_inference(monkeypatch, tmp_path):
    compiled, captured = _install_openvino(monkeypatch)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    adapter = OpenVINOAdapter()
    session = adapter.create_session(model, RuntimeSessionConfig())

    assert adapter.runtime_name == "openvino"
    assert adapter.available_providers == ("CPUExecutionProvider",)
    assert session.runtime_name == "openvino"
    assert session.runtime_version == "test-openvino"
    assert session.requested_provider == "CPUExecutionProvider"
    assert session.active_providers == ("CPUExecutionProvider",)
    assert session.inputs[0].name == "images"
    assert session.inputs[0].shape == (1, 3, 8, 8)
    assert session.inputs[0].dtype == "tensor(float)"
    assert session.outputs[0].name == "scores"
    assert session.outputs[0].shape == (1, 2)
    assert session.supports_profiling is False

    values = session.run(None, {"images": np.zeros((1, 3, 8, 8), dtype=np.float32)})
    np.testing.assert_allclose(values[0], [[0.2, 0.8]])
    assert list(compiled.request.last_inputs.values())[0].shape == (1, 3, 8, 8)
    assert captured["compile"][1] == "CPU"


def test_openvino_adapter_rejects_unavailable_device(monkeypatch, tmp_path):
    _install_openvino(monkeypatch, devices=("CPU",))
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    with pytest.raises(RuntimeSessionError, match="not available"):
        OpenVINOAdapter().create_session(
            model, RuntimeSessionConfig(provider="GPUExecutionProvider")
        )


def test_openvino_adapter_rejects_unsupported_profiling_and_threads(monkeypatch, tmp_path):
    _install_openvino(monkeypatch)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    with pytest.raises(RuntimeSessionError, match="profiling"):
        OpenVINOAdapter().create_session(
            model, RuntimeSessionConfig(profile_output_prefix=tmp_path / "profile")
        )
    with pytest.raises(RuntimeSessionError, match="inter-op"):
        OpenVINOAdapter().create_session(
            model, RuntimeSessionConfig(inter_op_num_threads=2)
        )


def test_openvino_session_close_and_compile_error(monkeypatch, tmp_path):
    _install_openvino(monkeypatch)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    session = OpenVINOAdapter().create_session(model, RuntimeSessionConfig())
    session.close()
    with pytest.raises(RuntimeSessionError, match="closed"):
        session.run(None, {})

    _install_openvino(monkeypatch, compile_error="bad model")
    with pytest.raises(RuntimeSessionError, match="could not compile"):
        OpenVINOAdapter().create_session(model, RuntimeSessionConfig())
