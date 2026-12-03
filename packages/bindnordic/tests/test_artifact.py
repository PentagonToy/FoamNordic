import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import joblib
import numpy as np
import pytest
from bindnordic.models.artifact import (
    AffineScaler,
    _write_bundle,
    load,
    normalize_scaler,
    read_payload,
    register_scaler_adapter,
)
from bindnordic.models import artifact as artifact_module
from bindnordic.models.payloads import write_joblib
from bindnordic.models.schema import model_format
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def test_generic_bundle_writer_is_internal() -> None:
    import bindnordic.models as models

    assert not hasattr(models, "write_bundle")


def test_bundle_export_is_atomic_for_concurrent_and_failed_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "model.fnom"
    payloads = (tmp_path / "first.joblib", tmp_path / "second.joblib")
    for path in payloads:
        path.write_bytes(path.stem.encode())

    def export(payload: Path) -> None:
        _write_bundle(destination, payload, payload.stem, "joblib", [("x", 1)], [("y", 1)])

    barrier = Barrier(2, timeout=5)
    copy = artifact_module.shutil.copyfileobj

    def concurrent_copy(source, output, length):
        copy(source, output, length)
        barrier.wait()

    with monkeypatch.context() as patch:
        patch.setattr(artifact_module.shutil, "copyfileobj", concurrent_copy)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(export, payloads))
    committed = destination.read_bytes()
    assert read_payload(destination).decode() == load(destination).name

    def failed_copy(source, output, length):
        output.write(source.read(1))
        raise OSError("copy failed")

    monkeypatch.setattr(artifact_module.shutil, "copyfileobj", failed_copy)
    with pytest.raises(OSError, match="copy failed"):
        export(payloads[0])
    assert destination.read_bytes() == committed
    assert not list(tmp_path.glob(".*.tmp"))


def test_round_trip_preserves_contract_scalers_and_payload():
    values = np.arange(30, dtype=float).reshape(10, 3)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        payload = root / "model.joblib"
        payload.write_bytes(b"payload")
        path = root / "model.fnom"
        _write_bundle(
            path,
            payload,
            "model",
            "joblib",
            [("x0", 1), ("x1", 1), ("x2", 1)],
            [("y", 1)],
            x_scaler=StandardScaler().fit(values),
            y_scaler=MinMaxScaler(clip=True).fit(values[:, :1]),
            runtime="sklearn",
            input_format="pandas",
        )
        artifact = load(path)
        assert artifact.name == "model"
        assert tuple(port.name for port in artifact.inputs) == ("x0", "x1", "x2")
        assert artifact.input_scaler.kind == "standard"
        assert artifact.output_scaler.kind == "minmax"
        assert artifact.input_format == "pandas"
        assert read_payload(path) == b"payload"


def test_named_input_formats_are_joblib_only():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        payload = root / "model.onnx"
        payload.write_bytes(b"payload")
        with pytest.raises(ValueError, match="only Joblib"):
            _write_bundle(
                root / "model.fnom",
                payload,
                "model",
                "onnx",
                [("x", 1)],
                [("y", 1)],
                input_format="polars",
            )


def test_session_defined_joblib_model_is_portable(tmp_path: Path) -> None:
    class SessionEstimator:
        def predict(self, values):
            return values

    SessionEstimator.__module__ = "__main__"
    main = sys.modules["__main__"]
    setattr(main, "SessionEstimator", SessionEstimator)
    path = tmp_path / "model.joblib"
    try:
        write_joblib(SessionEstimator(), path)
    finally:
        delattr(main, "SessionEstimator")

    restored = joblib.load(path)
    assert restored.predict([1.0, 2.0]) == [1.0, 2.0]


def test_invalid_bundle_size_is_rejected():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "broken.fnom"
        path.write_bytes(b"FNOMBIN\0")
        with pytest.raises(ValueError, match="truncated"):
            load(path)


def test_format_schema_centralizes_runtime_and_trust_rules():
    assert not model_format("compiled").is_executable("forest")
    assert model_format("compiled").is_executable("compiled")
    assert model_format("onnx").owns_compute_threads
    assert not model_format("table").owns_compute_threads
    assert not model_format("onnx").concurrent_evaluation
    assert model_format("table").concurrent_evaluation
    with pytest.raises(ValueError, match="runtime"):
        model_format("onnx").validate("python", False)


def test_artifact_reports_derived_execution_capabilities():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        payload = root / "table.bin"
        payload.write_bytes(b"payload")
        path = root / "table.fnom"
        _write_bundle(
            path,
            payload,
            "table",
            "table",
            [("x", 1)],
            [("y", 1)],
            runtime="table",
        )
        artifact = load(path)
        assert not artifact.owns_compute_threads
        assert artifact.as_dict()["capabilities"] == {
            "owns_compute_threads": False,
            "concurrent_evaluation": True,
        }


def test_custom_scaler_adapter_reuses_affine_wire_schema():
    class OffsetScaler:
        pass

    register_scaler_adapter(
        OffsetScaler,
        lambda _scaler, features: AffineScaler(
            "function", (1.0,) * features, (2.0,) * features
        ),
    )
    normalized = normalize_scaler(OffsetScaler(), 3)
    assert normalized.bias == (2.0, 2.0, 2.0)
