"""Metrics routes serving model benchmarks, PR curves, and cost-utility data."""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, Tuple
from fastapi import APIRouter, HTTPException, status

from src.config import get_settings

router = APIRouter(tags=["Metrics & Benchmarks"])

_metadata_lock = threading.Lock()
_metadata_cache: Dict[str, Tuple[int, Dict[str, Any]]] = {}


def get_cached_metadata(metadata_path: str) -> Dict[str, Any]:
    """Load and cache metadata.json keyed by (path, mtime_ns) to avoid per-request disk I/O."""
    mtime_ns = os.stat(metadata_path).st_mtime_ns
    with _metadata_lock:
        cached = _metadata_cache.get(metadata_path)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]
    with open(metadata_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    with _metadata_lock:
        _metadata_cache[metadata_path] = (mtime_ns, data)
    return data


@router.get(
    "/metrics",
    summary="Get model evaluation metrics, benchmark comparisons, and threshold curve",
)
def get_model_metrics() -> Dict[str, Any]:
    """Retrieve full performance metrics and PR-AUC trade-off curves."""
    metadata_path = get_settings().metadata_path
    try:
        return get_cached_metadata(metadata_path)
    except OSError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model metadata not found. Please train models first.",
        )
