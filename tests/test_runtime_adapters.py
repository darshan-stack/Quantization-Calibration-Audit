"""Contract and ONNX Runtime adapter tests without native ORT wheels."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from qca.runtime_adapters import ONNXRuntimeAdapter, RuntimeSessionConfig, RuntimeSessionError


class _Input:
    name = "images"
    shape = [1, 3, 8, 8]
    type = "tensor(float)"


class _Output:
    name = "scores"
    shape = [1, 4]
    type = "tensor(float)"


class _FakeSession:
    def __init__(self, *_args, providers=None, **_kwargs):
        self._providers = providers or []

    def get_providers(self):
        return self._providers

    def get_inputs(self):
        return [_Input()]

    def get_outputs(self):
        return [_Output()]

    def run(self, output_names, feeds):
        return [output_names, feeds]

    def end_profiling(self):
        return "profile.json"


def _install_ort(monkeypatch, *, providers=None, session_type=_FakeSession):
    ort = SimpleNamespace(
        __version__="test-version",
        get_available_providers=lambda: providers or ["CPUExecutionProvider"],
        SessionOptions=lambda: SimpleNamespace(
            intra_op_num_threads=0, inter_op_num_threads=0,
            enable_profiling=False, profile_file_prefix="",
        ),
        InferenceSession=session_type,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)


def test_adapter_maps_metadata_and_inference(monkeypatch, tmp_path):
    _install_ort(monkeypatch)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    session = ONNXRuntimeAdapter().create_session(model, RuntimeSessionConfig())
    assert session.runtime_name == "onnxruntime"
    assert session.runtime_version == "test-version"
    assert session.requested_provider == "CPUExecutionProvider"
    assert session.active_providers == ("CPUExecutionProvider",)
    assert session.inputs[0].name == "images"
    assert session.inputs[0].shape == (1, 3, 8, 8)
    assert session.inputs[0].dtype == "tensor(float)"
    assert session.outputs[0].name == "scores"
    assert session.run(["scores"], {"images": "tensor"}) == [
        ["scores"], {"images": "tensor"}
    ]


def test_adapter_preserves_thread_and_profile_options(monkeypatch, tmp_path):
    captured = {}

    def create_session(_path, sess_options=None, providers=None):
        captured["threads"] = (sess_options.intra_op_num_threads, sess_options.inter_op_num_threads)
        captured["profiling"] = sess_options.enable_profiling
        captured["prefix"] = sess_options.profile_file_prefix
        return _FakeSession(providers=providers)

    _install_ort(monkeypatch, session_type=create_session)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    session = ONNXRuntimeAdapter().create_session(
        model,
        RuntimeSessionConfig(
            intra_op_num_threads=3, inter_op_num_threads=2,
            profile_output_prefix=Path("runs/fp32"),
        ),
    )
    assert captured == {"threads": (3, 2), "profiling": True, "prefix": "runs/fp32"}
    assert session.end_profiling() == "profile.json"


def test_adapter_rejects_unavailable_provider(monkeypatch, tmp_path):
    _install_ort(monkeypatch, providers=["CPUExecutionProvider"])
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    with pytest.raises(RuntimeSessionError, match="not available"):
        ONNXRuntimeAdapter().create_session(
            model, RuntimeSessionConfig(provider="CUDAExecutionProvider")
        )


def test_adapter_rejects_fallback_provider(monkeypatch, tmp_path):
    class FallbackSession(_FakeSession):
        def __init__(self, *_args, **_kwargs):
            super().__init__(providers=["CPUExecutionProvider"])

    _install_ort(
        monkeypatch,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        session_type=FallbackSession,
    )
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    with pytest.raises(RuntimeSessionError, match="was not selected"):
        ONNXRuntimeAdapter().create_session(
            model, RuntimeSessionConfig(provider="CUDAExecutionProvider")
        )


def test_closed_session_rejects_inference(monkeypatch, tmp_path):
    _install_ort(monkeypatch)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fixture")
    session = ONNXRuntimeAdapter().create_session(model, RuntimeSessionConfig())
    session.close()
    with pytest.raises(RuntimeSessionError, match="closed"):
        session.run(None, {})
