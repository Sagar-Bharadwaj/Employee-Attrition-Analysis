"""JSON-safe response envelopes shared by backend modules."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def success(data: Any, metadata: dict | None = None) -> dict:
    return {"success": True, "data": json_safe(data), "error": None,
            "metadata": json_safe(metadata or {})}


def failure(code: str, message: str, metadata: dict | None = None, data: Any = None) -> dict:
    return {"success": False, "data": json_safe(data),
            "error": {"code": code, "message": str(message)},
            "metadata": json_safe(metadata or {})}
