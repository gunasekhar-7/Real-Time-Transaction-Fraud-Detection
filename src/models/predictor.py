"""Low-latency inference wrapper for production scoring."""

from __future__ import annotations

import json
import os
import pickle
import threading
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import get_settings
from src.data.schema import account_from_values
from src.evaluation.metrics import IsotonicCalibrator
from src.features.pipeline import FeaturePipeline
from src.explainability.explainer import FraudShapExplainer
from src.observability import increment

APPROVE_RATIO = 0.5
FALLBACK_THRESHOLDS = (0.35, 0.70)


def serving_thresholds(decline_threshold: float) -> tuple[float, float]:
    """Split one decline threshold into (approve, decline) bands.

    Above the cost-optimal decline threshold the transaction is declined; the
    lower half of that band goes to manual review. Approve must stay strictly
    above zero because the request schema rejects 0.
    """
    decline = round(float(decline_threshold), 4)
    approve = max(0.01, round(decline * APPROVE_RATIO, 4))
    return approve, decline


def load_serving_thresholds(metadata_path: Optional[str] = None) -> tuple[float, float]:
    """Read the cost-optimal threshold from metadata, with a safe fallback.

    A missing or malformed file must not take scoring offline, so it falls back
    to the prototype defaults instead of raising at import time.
    """
    path = metadata_path or get_settings().metadata_path
    try:
        with open(path, "r") as f:
            metadata = json.load(f)
        decline = float(metadata["optimal_threshold"])
    except (OSError, KeyError, TypeError, ValueError):
        return FALLBACK_THRESHOLDS

    approve, decline = serving_thresholds(decline)
    if not 0.0 < approve < decline < 1.0:
        return FALLBACK_THRESHOLDS
    return approve, decline


class FraudPredictor:
    """Production inference engine encapsulating model, feature pipeline, and SHAP explainer."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        pipeline_path: Optional[str] = None,
        explainer_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
        approve_threshold: float = 0.35,
        decline_threshold: float = 0.70,
        cache_size: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.model_path = model_path or settings.model_path
        self.pipeline_path = pipeline_path or settings.pipeline_path
        self.explainer_path = explainer_path or settings.explainer_path
        self.metadata_path = (
            metadata_path
            if metadata_path is not None
            else (settings.metadata_path if model_path is None else None)
        )
        self.approve_threshold = approve_threshold
        self.decline_threshold = decline_threshold

        self.model = None
        self.pipeline: Optional[FeaturePipeline] = None
        self.explainer: Optional[FraudShapExplainer] = None
        self.calibrator: Optional[IsotonicCalibrator] = None

        self._cache_size = cache_size or settings.predictor_cache_size
        self._recent: "OrderedDict[tuple[str, str], Dict[str, Any]]" = OrderedDict()
        # shortcut: one process-wide lock; move dedupe to Redis when running >1 worker
        self._lock = threading.Lock()

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if os.path.exists(self.model_path):
            with open(self.model_path, "rb") as f:
                self.model = pickle.load(f)
        if os.path.exists(self.pipeline_path):
            with open(self.pipeline_path, "rb") as f:
                self.pipeline = pickle.load(f)
        if os.path.exists(self.explainer_path):
            with open(self.explainer_path, "rb") as f:
                self.explainer = pickle.load(f)
        if self.metadata_path and os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    cal_data = json.load(f).get("calibrator")
                if isinstance(cal_data, dict):
                    self.calibrator = IsotonicCalibrator.from_dict(cal_data)
            except (OSError, ValueError, KeyError, TypeError):
                self.calibrator = None
        if self.explainer is not None and self.pipeline is not None:
            self.explainer.attach_categories(self.pipeline.categories)
        self.warm_up()

    def warm_up(self) -> None:
        """Pay first-call costs (booster + SHAP base value) at startup, not on a request."""
        if not self.is_ready or not self.pipeline.feature_columns:
            return
        vector = np.zeros((1, len(self.pipeline.feature_columns)), dtype=np.float32)
        prob = self._calibrate(self._probability(vector))
        if self.explainer is not None:
            self.explainer.explain_transaction(vector[0], fraud_prob=prob)

    def update_thresholds(self, approve_threshold: float, decline_threshold: float) -> None:
        """Atomically update decision thresholds under the predictor lock."""
        with self._lock:
            self.approve_threshold = float(approve_threshold)
            self.decline_threshold = float(decline_threshold)

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.pipeline is not None

    @property
    def cache_entries(self) -> int:
        """Idempotency entries currently retained (bounded by cache_size)."""
        return len(self._recent)

    def predict_single(
        self,
        transaction_dict: Dict[str, Any],
        include_shap: bool = True,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Score a transaction.

        A repeat of the same (account, transaction_id) reuses the first call's
        features and probability, so a gateway retry cannot change the decision.
        """
        # Phase 1: feature transform, cache lookup, and scoring under lock
        with self._lock:
            if not self.is_ready:
                self._load_artifacts()
                if not self.is_ready:
                    raise RuntimeError("FraudPredictor artifacts are not loaded.")

            tx_id = transaction_dict.get("transaction_id")
            account = account_from_values(
                transaction_dict.get("card1"), transaction_dict.get("addr1")
            )
            key = (account, str(tx_id)) if tx_id else None

            entry = self._recent.get(key) if key else None
            if entry is None:
                if key:
                    increment("fraud_prediction_cache_misses_total")
                vector = self.pipeline.transform_single(transaction_dict)
                prob = self._calibrate(self._probability(vector))
                if key:
                    self._recent[key] = {"probability": prob, "vector": vector}
                    while len(self._recent) > self._cache_size:
                        self._recent.popitem(last=False)
            else:
                self._recent.move_to_end(key)
                vector, prob = entry["vector"], entry["probability"]
                increment("fraud_prediction_cache_hits_total")

            decision, risk_tier, active_threshold = self._decide(prob, threshold)
            increment("fraud_decisions_total", {"decision": decision})

            result: Dict[str, Any] = {
                "transaction_id": str(tx_id) if tx_id else f"tx_gen_{uuid.uuid4().hex[:12]}",
                "fraud_probability": round(prob, 4),
                "decision": decision,
                "risk_tier": risk_tier,
                "threshold_used": round(active_threshold, 3),
            }

        # Phase 2: SHAP explanation outside the lock (read-only explainer)
        if include_shap and self.explainer is not None:
            result["explanation"] = self._explain(vector, prob)
        return result

    def predict_batch(
        self,
        transactions: List[Dict[str, Any]],
        threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Score a batch with sequential causal features and one vectorized model call."""
        if not transactions:
            return []

        with self._lock:
            if not self.is_ready:
                self._load_artifacts()
                if not self.is_ready:
                    raise RuntimeError("FraudPredictor artifacts are not loaded.")

            slots: List[Dict[str, Any]] = []
            uncached_indices: List[int] = []
            uncached_vectors: List[np.ndarray] = []

            for idx, tx in enumerate(transactions):
                tx_id = tx.get("transaction_id")
                account = account_from_values(tx.get("card1"), tx.get("addr1"))
                key = (account, str(tx_id)) if tx_id else None
                entry = self._recent.get(key) if key else None
                if entry is not None:
                    self._recent.move_to_end(key)
                    increment("fraud_prediction_cache_hits_total")
                    slots.append({"tx_id": tx_id, "key": key, "prob": entry["probability"]})
                else:
                    if key:
                        increment("fraud_prediction_cache_misses_total")
                    vector = self.pipeline.transform_single(tx)
                    slots.append({"tx_id": tx_id, "key": key, "vector": vector})
                    uncached_indices.append(idx)
                    uncached_vectors.append(vector[0])

            if uncached_vectors:
                matrix = np.asarray(uncached_vectors, dtype=np.float32)
                probs = self._calibrate_batch(self._probabilities_batch(matrix))
                for idx, prob_val in zip(uncached_indices, probs):
                    prob = float(prob_val)
                    slot = slots[idx]
                    slot["prob"] = prob
                    key = slot["key"]
                    if key:
                        self._recent[key] = {
                            "probability": prob,
                            "vector": slot["vector"].reshape(1, -1),
                        }
                        while len(self._recent) > self._cache_size:
                            self._recent.popitem(last=False)

            results: List[Dict[str, Any]] = []
            for slot in slots:
                prob = float(slot["prob"])
                tx_id = slot["tx_id"]
                decision, risk_tier, active_threshold = self._decide(prob, threshold)
                increment("fraud_decisions_total", {"decision": decision})
                results.append(
                    {
                        "transaction_id": (
                            str(tx_id) if tx_id else f"tx_gen_{uuid.uuid4().hex[:12]}"
                        ),
                        "fraud_probability": round(prob, 4),
                        "decision": decision,
                        "risk_tier": risk_tier,
                        "threshold_used": round(active_threshold, 3),
                    }
                )
            return results

    def _calibrate(self, prob: float) -> float:
        if self.calibrator is None:
            return float(prob)
        return self.calibrator.transform_one(prob)

    def _calibrate_batch(self, probs: np.ndarray) -> np.ndarray:
        if self.calibrator is None:
            return probs
        return self.calibrator.transform(probs)

    def _as_model_input(self, matrix: np.ndarray) -> Any:
        """Wrap matrix as a DataFrame with integer category dtypes when XGBoost uses categoricals."""
        if (
            self.pipeline is not None
            and getattr(self.model, "enable_categorical", False)
            and self.pipeline.model_categorical_columns
        ):
            frame = pd.DataFrame(matrix, columns=self.pipeline.feature_columns)
            for col in self.pipeline.model_categorical_columns:
                vocab = self.pipeline.categories.get(col)
                if vocab is not None:
                    codes = frame[col].fillna(-1).astype(np.int32).to_numpy()
                    cats = np.arange(len(vocab), dtype=np.int32)
                    frame[col] = pd.Categorical.from_codes(codes, categories=cats)
            return frame
        return matrix

    def _probabilities_batch(self, matrix: np.ndarray) -> np.ndarray:
        if hasattr(self.model, "booster_"):
            return np.asarray(self.model.booster_.predict(matrix), dtype=float)
        return np.asarray(self.model.predict_proba(self._as_model_input(matrix))[:, 1], dtype=float)

    def _probability(self, vector: np.ndarray) -> float:
        return float(self._probabilities_batch(vector)[0])

    def _decide(self, prob: float, threshold: Optional[float] = None) -> tuple[str, str, float]:
        active_threshold = threshold if threshold is not None else self.decline_threshold
        if prob < self.approve_threshold:
            return "APPROVE", "LOW", active_threshold
        if prob < active_threshold:
            return "MANUAL_REVIEW", "MEDIUM", active_threshold
        return "DECLINE", "HIGH", active_threshold

    def _explain(self, vector: np.ndarray, prob: float) -> Dict[str, Any]:
        increment("fraud_shap_explanations_total")
        explanation = self.explainer.explain_transaction(vector, fraud_prob=prob, top_k=4)
        return {
            "base_value": explanation.base_value,
            "top_risk_factors": explanation.top_risk_factors,
            "top_protective_factors": explanation.top_protective_factors,
        }
