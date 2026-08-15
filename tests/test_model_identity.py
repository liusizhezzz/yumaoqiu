from __future__ import annotations

import os
import sys
import types
from hashlib import sha256
from pathlib import Path

import pytest

from badminton_highlight import model_identity
from badminton_highlight.model_identity import (
    ModelIdentityError,
    resolve_person_detector,
)
from badminton_highlight.signals import UltralyticsPersonDetector


def test_same_name_changed_bytes_change_digest(tmp_path: Path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    weight = root / "yolo11n.pt"
    weight.write_bytes(b"first")
    first = resolve_person_detector(
        {
            "person_detector": {
                "provider": "ultralytics",
                "model": "yolo11n.pt",
                "device": "cpu",
            }
        },
        root,
    )
    weight.write_bytes(b"second")
    second = resolve_person_detector(
        {
            "person_detector": {
                "provider": "ultralytics",
                "model": "yolo11n.pt",
                "device": "cpu",
            }
        },
        root,
    )
    assert first is not None and second is not None
    assert first.weight_digest != second.weight_digest
    first.close()
    second.close()


@pytest.mark.parametrize(
    "name", ["../secret.pt", "/tmp/model.pt", "nested/model.pt", "C:\\secret.pt"]
)
def test_model_name_cannot_escape_root(tmp_path: Path, name: str) -> None:
    with pytest.raises(ModelIdentityError, match="logical model name"):
        resolve_person_detector(
            {"person_detector": {"provider": "ultralytics", "model": name}},
            tmp_path,
        )


def test_absent_detector_config_preserves_legacy_fallback(tmp_path: Path) -> None:
    assert resolve_person_detector({}, tmp_path) is None


@pytest.mark.parametrize(
    "config",
    [
        {"person_detector": {}},
        {"person_detector": {"provider": "motion_component", "model": "none"}},
        {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt", "device": "cuda"}},
    ],
)
def test_explicit_invalid_detector_config_is_rejected(
    tmp_path: Path, config: dict[str, object]
) -> None:
    with pytest.raises(ModelIdentityError):
        resolve_person_detector(config, tmp_path)


def test_symlinked_weight_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"weights")
    (root / "yolo11n.pt").symlink_to(outside)

    with pytest.raises(ModelIdentityError, match="regular non-symlink"):
        resolve_person_detector(
            {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt"}},
            root,
        )


def test_public_manifest_excludes_weight_path(tmp_path: Path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    (root / "yolo11n.pt").write_bytes(b"weights")

    resolved = resolve_person_detector(
        {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt"}},
        root,
    )

    assert resolved is not None
    assert resolved.public_manifest() == {
        "provider": "ultralytics",
        "model": "yolo11n.pt",
        "device": "cpu",
        "digest": f"sha256:{resolved.weight_digest}",
    }
    resolved.close()


def test_resolution_keeps_open_weight_when_name_swaps_to_escaping_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    root.mkdir()
    expected_bytes = b"verified model bytes"
    weight = root / "yolo11n.pt"
    weight.write_bytes(expected_bytes)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside bytes")
    real_open = model_identity.os.open

    def open_and_swap(
        path: str | bytes | Path,
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        if path == "yolo11n.pt" and dir_fd is not None:
            weight.unlink()
            weight.symlink_to(outside)
        return descriptor

    monkeypatch.setattr(model_identity.os, "open", open_and_swap)

    resolved = resolve_person_detector(
        {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt"}},
        root,
    )

    assert resolved is not None
    assert weight.is_symlink()
    assert resolved.weight_path != weight
    assert resolved.weight_path.read_bytes() == expected_bytes
    assert resolved.weight_digest == sha256(expected_bytes).hexdigest()
    resolved.close()


def test_model_loader_receives_verified_snapshot_after_original_is_replaced(
    tmp_path: Path,
) -> None:
    root = tmp_path / "models"
    root.mkdir()
    expected_bytes = b"verified model bytes"
    weight = root / "yolo11n.pt"
    weight.write_bytes(expected_bytes)
    resolved = resolve_person_detector(
        {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt"}},
        root,
    )
    assert resolved is not None
    weight.write_bytes(b"replacement bytes")
    supplied: list[tuple[str, bytes]] = []

    def model_loader(model_source: str) -> object:
        source = Path(model_source)
        supplied.append((source.name, source.read_bytes()))
        return object()

    detector = UltralyticsPersonDetector(
        resolved.weight_path,
        model_factory=model_loader,
        weight_source=resolved.weight_source,
    )
    detector._load()

    assert supplied == [("yolo11n.pt", expected_bytes)]
    assert sha256(supplied[0][1]).hexdigest() == resolved.weight_digest
    resolved.close()


def test_model_loader_uses_verified_bytes_after_snapshot_entry_is_replaced(
    tmp_path: Path,
) -> None:
    root = tmp_path / "models"
    root.mkdir()
    expected_bytes = b"verified model bytes"
    (root / "yolo11n.pt").write_bytes(expected_bytes)
    resolved = resolve_person_detector(
        {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt"}},
        root,
    )
    assert resolved is not None
    resolved.weight_path.unlink()
    resolved.weight_path.write_bytes(b"replaced snapshot bytes")
    supplied: list[tuple[str, bytes]] = []

    def model_loader(model_source: str) -> object:
        source = Path(model_source)
        supplied.append((source.name, source.read_bytes()))
        return object()

    detector = UltralyticsPersonDetector(
        resolved.weight_path,
        model_factory=model_loader,
        weight_source=resolved.weight_source,
    )
    detector._load()

    assert supplied == [("yolo11n.pt", expected_bytes)]
    assert sha256(supplied[0][1]).hexdigest() == resolved.weight_digest
    resolved.close()


def test_snapshot_publication_rejects_replaced_linked_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    root.mkdir()
    (root / "yolo11n.pt").write_bytes(b"verified model bytes")
    real_link = model_identity.os.link

    def link_and_replace(
        source: str,
        destination: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        real_link(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
        )
        snapshot = root / ".verified" / destination
        snapshot.unlink()
        snapshot.write_bytes(b"replaced linked snapshot")

    monkeypatch.setattr(model_identity.os, "link", link_and_replace)

    with pytest.raises(ModelIdentityError, match="snapshot digest mismatch"):
        resolve_person_detector(
            {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt"}},
            root,
        )


def test_default_model_loader_consumes_verified_source_through_pt_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    root.mkdir()
    (root / "yolo11n.pt").write_bytes(b"verified model bytes")
    resolved = resolve_person_detector(
        {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt"}},
        root,
    )
    assert resolved is not None

    loaded: list[tuple[str, bytes]] = []
    model = object()

    def fake_yolo(path: str) -> object:
        source = Path(path)
        loaded.append((source.name, source.read_bytes()))
        return model

    fake_ultralytics = types.ModuleType("ultralytics")
    monkeypatch.setattr(fake_ultralytics, "YOLO", fake_yolo, raising=False)
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)
    detector = UltralyticsPersonDetector(
        resolved.weight_path, weight_source=resolved.weight_source
    )

    assert detector._load() is model
    assert loaded == [("yolo11n.pt", b"verified model bytes")]
    resolved.close()


def test_default_model_loader_rejects_mutable_path_without_verified_source() -> None:
    detector = UltralyticsPersonDetector("yolo11n.pt")

    with pytest.raises(RuntimeError, match="verified weight source"):
        detector._load()


def test_colliding_live_resolutions_keep_unique_loader_sources(
    tmp_path: Path,
) -> None:
    root = tmp_path / "models"
    root.mkdir()
    expected_bytes = b"same model bytes"
    (root / "left.pt").write_bytes(expected_bytes)
    (root / "right.pt").write_bytes(expected_bytes)
    left = resolve_person_detector(
        {"person_detector": {"provider": "ultralytics", "model": "left.pt"}},
        root,
    )
    right = resolve_person_detector(
        {"person_detector": {"provider": "ultralytics", "model": "right.pt"}},
        root,
    )
    assert left is not None and right is not None
    loaded: list[tuple[str, bytes]] = []

    def model_loader(model_source: str) -> object:
        source = Path(model_source)
        loaded.append((source.name, source.read_bytes()))
        return object()

    try:
        UltralyticsPersonDetector(
            left.weight_path,
            model_factory=model_loader,
            weight_source=left.weight_source,
        )._load()
        assert loaded == [("left.pt", expected_bytes)]

        right.close()
        left.weight_path.unlink()
        left.weight_path.write_bytes(b"mutable replacement")
        UltralyticsPersonDetector(
            left.weight_path,
            model_factory=model_loader,
            weight_source=left.weight_source,
        )._load()
        assert loaded == [
            ("left.pt", expected_bytes),
            ("left.pt", expected_bytes),
        ]

        left.weight_path.write_bytes(expected_bytes)
        (root / "third.pt").write_bytes(expected_bytes)
        (root / "fourth.pt").write_bytes(expected_bytes)
        third = resolve_person_detector(
            {"person_detector": {"provider": "ultralytics", "model": "third.pt"}},
            root,
        )
        fourth = resolve_person_detector(
            {"person_detector": {"provider": "ultralytics", "model": "fourth.pt"}},
            root,
        )
        assert third is not None and fourth is not None
        try:
            third.close()
            UltralyticsPersonDetector(
                fourth.weight_path,
                model_factory=model_loader,
                weight_source=fourth.weight_source,
            )._load()
            assert loaded[-1] == ("fourth.pt", expected_bytes)
        finally:
            fourth.close()
    finally:
        left.close()
        right.close()


def test_acquired_source_cannot_read_reused_descriptor_after_close(tmp_path: Path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    expected_bytes = b"verified model bytes"
    (root / "yolo11n.pt").write_bytes(expected_bytes)
    resolved = resolve_person_detector(
        {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt"}},
        root,
    )
    assert resolved is not None
    source = resolved.weight_source
    unrelated = tmp_path / "unrelated.bin"
    unrelated.write_bytes(b"unrelated bytes")

    resolved.close()
    temporary_fd = os.open(unrelated, os.O_RDONLY)
    unrelated_fd = source.descriptor
    if temporary_fd != unrelated_fd:
        os.dup2(temporary_fd, unrelated_fd)
        os.close(temporary_fd)
    try:
        try:
            with source.open() as stream:
                loaded = stream.read()
        except ModelIdentityError:
            return
        assert loaded == expected_bytes
    finally:
        os.close(unrelated_fd)


def test_close_is_idempotent_after_descriptor_number_is_reused(tmp_path: Path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    (root / "yolo11n.pt").write_bytes(b"verified model bytes")
    resolved = resolve_person_detector(
        {"person_detector": {"provider": "ultralytics", "model": "yolo11n.pt"}},
        root,
    )
    assert resolved is not None
    descriptor = resolved.weight_source.descriptor
    unrelated = tmp_path / "unrelated.bin"
    unrelated.write_bytes(b"unrelated bytes")

    resolved.close()
    temporary_fd = os.open(unrelated, os.O_RDONLY)
    unrelated_fd = descriptor
    if temporary_fd != unrelated_fd:
        os.dup2(temporary_fd, unrelated_fd)
        os.close(temporary_fd)
    try:
        resolved.close()
        assert os.read(unrelated_fd, 1) == b"u"
    finally:
        os.close(unrelated_fd)
