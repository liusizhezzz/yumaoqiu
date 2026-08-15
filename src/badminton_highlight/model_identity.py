"""Fail-closed identity resolution for configured person-detector weights."""

from __future__ import annotations

import errno
import os
import re
import stat
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import RLock

_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SNAPSHOT_DIRECTORY = ".verified"
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC


class ModelIdentityError(ValueError):
    """An explicit person-detector configuration cannot be safely resolved."""


@dataclass(frozen=True)
class ResolvedPersonDetector:
    provider: str
    model_name: str
    weight_path: Path
    weight_digest: str
    device: str
    weight_source: VerifiedWeightSource

    def public_manifest(self) -> dict[str, str]:
        return {
            "provider": self.provider,
            "model": self.model_name,
            "device": self.device,
            "digest": f"sha256:{self.weight_digest}",
        }

    def close(self) -> None:
        self.weight_source.close()


@dataclass
class VerifiedWeightSource:
    """An exact-byte source for a descriptor-aware model loader."""

    model_name: str
    descriptor: int
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def open(self) -> object:
        with self._lock:
            if self._closed:
                raise ModelIdentityError("verified model descriptor is unavailable")
            try:
                before = os.fstat(self.descriptor)
                offset = 0
                chunks: list[bytes] = []
                while offset < before.st_size:
                    chunk = os.pread(self.descriptor, 1024 * 1024, offset)
                    if not chunk:
                        raise ModelIdentityError(
                            "verified model descriptor ended unexpectedly"
                        )
                    chunks.append(chunk)
                    offset += len(chunk)
                after = os.fstat(self.descriptor)
            except OSError as error:
                raise ModelIdentityError(
                    "verified model descriptor is unavailable"
                ) from error
            if _file_identity(before) != _file_identity(after):
                raise ModelIdentityError("verified model descriptor changed while read")
        return BytesIO(b"".join(chunks))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                os.close(self.descriptor)
            except OSError as error:
                if error.errno != errno.EBADF:
                    raise
            self._closed = True


def resolve_person_detector(
    config: Mapping[str, object], model_root: Path
) -> ResolvedPersonDetector | None:
    """Resolve explicit YOLO weights under ``model_root`` and hash their bytes.

    A missing key retains the legacy motion-component fallback. Explicit weight
    bytes are opened relative to a controlled directory descriptor without
    following symlinks, then materialized into a private content-addressed
    snapshot. The snapshot, not the mutable logical model path, is supplied to
    later model construction.
    """

    if "person_detector" not in config:
        return None
    raw = config["person_detector"]
    if not isinstance(raw, Mapping):
        raise ModelIdentityError("person detector config must be an object")
    if set(raw) - {"provider", "model", "device"}:
        raise ModelIdentityError("person detector config contains unsupported fields")

    provider = raw.get("provider")
    model_name = raw.get("model", "yolo11n.pt")
    device = raw.get("device", "cpu")
    if not isinstance(model_name, str) or not _MODEL_NAME.fullmatch(model_name):
        raise ModelIdentityError("logical model name must be a safe basename")
    if provider != "ultralytics":
        raise ModelIdentityError("person detector provider must be ultralytics")
    if device != "cpu":
        raise ModelIdentityError("person detector device must be cpu")

    root = Path(model_root).expanduser().resolve()
    root_fd = _open_directory(root, "model root")
    try:
        weight_fd = _open_weight(root_fd, model_name)
        try:
            before = os.fstat(weight_fd)
            if not stat.S_ISREG(before.st_mode):
                raise ModelIdentityError(
                    "configured model must be a regular non-symlink file"
                )
            digest, snapshot_name, snapshot_fd = _materialize_verified_snapshot(
                root_fd, weight_fd, before, model_name
            )
        finally:
            os.close(weight_fd)
    finally:
        os.close(root_fd)

    source = VerifiedWeightSource(model_name=model_name, descriptor=snapshot_fd)
    return ResolvedPersonDetector(
        provider="ultralytics",
        model_name=model_name,
        weight_path=root / _SNAPSHOT_DIRECTORY / snapshot_name,
        weight_digest=digest,
        device="cpu",
        weight_source=source,
    )


def _open_directory(path: Path, label: str) -> int:
    try:
        descriptor = os.open(path, _READ_FLAGS | os.O_DIRECTORY)
    except OSError as error:
        raise ModelIdentityError(f"{label} is unavailable") from error
    try:
        if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise ModelIdentityError(f"{label} is not a directory")
    except Exception:
        os.close(descriptor)
        raise
    return descriptor


def _open_weight(root_fd: int, model_name: str) -> int:
    try:
        return os.open(model_name, _READ_FLAGS, dir_fd=root_fd)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ModelIdentityError(
                "configured model must be a regular non-symlink file"
            ) from error
        raise ModelIdentityError("configured model weight file is unavailable") from error


def _materialize_verified_snapshot(
    root_fd: int, weight_fd: int, before: os.stat_result, model_name: str
) -> tuple[str, str, int]:
    snapshot_fd = _open_snapshot_directory(root_fd)
    temporary_name: str | None = f".{uuid.uuid4().hex}.tmp"
    temporary_fd: int | None = None
    verified_fd: int | None = None
    try:
        temporary_fd = os.open(
            temporary_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
            0o600,
            dir_fd=snapshot_fd,
        )
        digest = sha256()
        while chunk := os.read(weight_fd, 1024 * 1024):
            digest.update(chunk)
            _write_all(temporary_fd, chunk)
        after = os.fstat(weight_fd)
        if _file_identity(before) != _file_identity(after):
            raise ModelIdentityError("configured model changed while its digest was computed")
        os.fsync(temporary_fd)
        os.fchmod(temporary_fd, 0o400)
        verified_fd = os.open(temporary_name, _READ_FLAGS, dir_fd=snapshot_fd)
        _verify_descriptor(verified_fd, digest.hexdigest())

        digest_hex = digest.hexdigest()
        snapshot_name = f"{digest_hex}{Path(model_name).suffix}"
        try:
            os.link(
                temporary_name,
                snapshot_name,
                src_dir_fd=snapshot_fd,
                dst_dir_fd=snapshot_fd,
            )
        except FileExistsError:
            pass
        _verify_snapshot(snapshot_fd, snapshot_name, digest_hex)
        os.unlink(temporary_name, dir_fd=snapshot_fd)
        temporary_name = None
        os.close(temporary_fd)
        temporary_fd = None
        returned_fd = verified_fd
        verified_fd = None
        return digest_hex, snapshot_name, returned_fd
    finally:
        if verified_fd is not None:
            os.close(verified_fd)
        if temporary_fd is not None:
            os.close(temporary_fd)
        try:
            if temporary_name is not None:
                os.unlink(temporary_name, dir_fd=snapshot_fd)
        except FileNotFoundError:
            pass
        finally:
            os.close(snapshot_fd)


def _open_snapshot_directory(root_fd: int) -> int:
    try:
        os.mkdir(_SNAPSHOT_DIRECTORY, mode=0o700, dir_fd=root_fd)
    except FileExistsError:
        pass
    snapshot_fd = _open_directory_from(root_fd, _SNAPSHOT_DIRECTORY, "model snapshot")
    try:
        os.fchmod(snapshot_fd, 0o700)
    except OSError:
        os.close(snapshot_fd)
        raise ModelIdentityError("model snapshot directory cannot be secured") from None
    return snapshot_fd


def _open_directory_from(root_fd: int, name: str, label: str) -> int:
    try:
        descriptor = os.open(name, _READ_FLAGS | os.O_DIRECTORY, dir_fd=root_fd)
    except OSError as error:
        raise ModelIdentityError(f"{label} is unavailable") from error
    try:
        if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise ModelIdentityError(f"{label} is not a directory")
    except Exception:
        os.close(descriptor)
        raise
    return descriptor


def _verify_snapshot(snapshot_fd: int, name: str, expected_digest: str) -> None:
    try:
        descriptor = os.open(name, _READ_FLAGS, dir_fd=snapshot_fd)
    except OSError as error:
        raise ModelIdentityError("verified model snapshot is unavailable") from error
    try:
        _verify_descriptor(descriptor, expected_digest)
    finally:
        os.close(descriptor)


def _verify_descriptor(descriptor: int, expected_digest: str) -> None:
    before = os.fstat(descriptor)
    if not stat.S_ISREG(before.st_mode):
        raise ModelIdentityError("verified model snapshot is not a regular file")
    digest = sha256()
    while chunk := os.read(descriptor, 1024 * 1024):
        digest.update(chunk)
    after = os.fstat(descriptor)
    if _file_identity(before) != _file_identity(after):
        raise ModelIdentityError("verified model snapshot changed while it was checked")
    if digest.hexdigest() != expected_digest:
        raise ModelIdentityError("verified model snapshot digest mismatch")
    os.lseek(descriptor, 0, os.SEEK_SET)


def _file_identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def _write_all(descriptor: int, chunk: bytes) -> None:
    view = memoryview(chunk)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("unable to write verified model snapshot")
        view = view[written:]
