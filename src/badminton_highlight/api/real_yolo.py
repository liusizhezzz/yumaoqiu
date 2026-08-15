"""Invariant for Web-managed real YOLO analysis requests."""

from collections.abc import Mapping

REAL_YOLO_PERSON_DETECTOR = {
    "provider": "ultralytics",
    "model": "yolo11n.pt",
    "device": "cpu",
}


def has_real_yolo_person_detector(config: Mapping[str, object]) -> bool:
    """Return whether persisted configuration selects the required detector."""
    return config.get("person_detector") == REAL_YOLO_PERSON_DETECTOR
