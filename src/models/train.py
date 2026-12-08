"""Training pipeline for LightGBM, XGBoost, and a baseline on IEEE-CIS."""

from __future__ import annotations

import json
import os
import pickle
import sys
from dataclasses import asdict
from typing import Any, Dict, List

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import lightgbm as lgb
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.data.ieee import load_ieee, time_split_three_way
from src.data.schema import AMOUNT_COL, ID_COL, TARGET
from src.evaluation.cost_utility import CostMatrix, CostUtilityOptimizer
from src.evaluation.metrics import (
    IsotonicCalibrator,
    calculate_evaluation_metrics,
    calibration_report,
    compute_pr_curve,
)
from src.explainability.explainer import FraudShapExplainer
from src.features.pipeline import FeaturePipeline
from src.models.baseline import IsolationForestBaseline
from src.models.predictor import serving_thresholds


def _with_categorical_dtypes(
    frame: pd.DataFrame,
    categories: Dict[str, pd.Index],
    categorical_cols: List[str],
) -> pd.DataFrame:
    """Cast encoded float codes to shared integer CategoricalDtype for XGBoost."""
    out = frame.copy()
    for col in categorical_cols:
        if col in out.columns and col in categories:
            codes = out[col].fillna(-1).astype(np.int32).to_numpy()
            cats = np.arange(len(categories[col]), dtype=np.int32)
            out[col] = pd.Categorical.from_codes(codes, categories=cats)
    return out


def save_pipeline(pipeline: FeaturePipeline, path: str) -> None:
    """Persist the pipeline with empty account history so serving starts clean."""
    pipeline.aggregator.clear()
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)


def _metrics(y_true: np.ndarray, probs: np.ndarray, name: str) -> Dict[str, Any]:
    metrics = calculate_evaluation_metrics(y_true, probs, threshold=0.5)
    metrics["model_name"] = name
    return metrics


def train_and_evaluate_all(
    output_dir: str = "models",
    val_frac: float = 0.15,
    test_frac: float = 0.20,
) -> Dict[str, Any]:
    """Train baseline and supervised models with strict train/val/test separation."""
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 70)
    print("[STEP 1] Loading IEEE-CIS training data...")
    print("=" * 70)
    df = load_ieee()
    print(f"Total Transactions: {len(df):,}")
    print(f"Fraud Count: {int(df[TARGET].sum()):,} ({df[TARGET].mean() * 100:.3f}%)")

    print("\n" + "=" * 70)
    print("[STEP 2] Chronological 3-way split (train / val / test) & features...")
    print("=" * 70)
    train_df, val_df, test_df = time_split_three_way(df, val_frac=val_frac, test_frac=test_frac)
    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    del df

    pipeline = FeaturePipeline()
    X_train, y_train = pipeline.fit_transform(train_df)
    X_val, y_val = pipeline.transform(val_df)
    X_test, y_test = pipeline.transform(test_df)
    print(
        f"Features: {len(pipeline.feature_columns)} selected from "
        f"{len(pipeline.numeric_columns) + len(pipeline.categorical_columns)} candidates "
        f"({len(pipeline.model_categorical_columns)} categorical)"
    )

    val_amounts = val_df.loc[X_val.index, AMOUNT_COL].to_numpy(dtype=float)
    test_amounts = test_df.loc[X_test.index, AMOUNT_COL].to_numpy(dtype=float)
    y_train_arr = y_train.to_numpy()
    y_val_arr = y_val.to_numpy()
    y_test_arr = y_test.to_numpy()
    categorical = pipeline.model_categorical_columns

    X_train_xgb = _with_categorical_dtypes(X_train, pipeline.categories, categorical)
    X_val_xgb = _with_categorical_dtypes(X_val, pipeline.categories, categorical)
    X_test_xgb = _with_categorical_dtypes(X_test, pipeline.categories, categorical)

    neg_count = int((y_train_arr == 0).sum())
    pos_count = int((y_train_arr == 1).sum())
    scale_pos_weight = float(neg_count / max(1, pos_count))
    print(f"Computed scale_pos_weight: {scale_pos_weight:.2f}")

    candidates: Dict[str, Any] = {}
    benchmark_results: List[Dict[str, Any]] = []

    print("\n" + "=" * 70)
    print("[MODEL 1] Training Unsupervised Baseline (Isolation Forest)...")
    print("=" * 70)
    iso_forest = IsolationForestBaseline(contamination=float(y_train_arr.mean()), random_state=42)
    iso_forest.fit(X_train)
    iso_test_scores = iso_forest.predict_anomaly_score(X_test)
    iso_metrics = _metrics(y_test_arr, iso_test_scores, "Isolation Forest (Unsupervised Baseline)")
    benchmark_results.append(iso_metrics)
    print(
        f"Baseline Test PR-AUC: {iso_metrics['pr_auc']:.4f} | ROC-AUC: {iso_metrics['roc_auc']:.4f}"
    )

    print("\n" + "=" * 70)
    print("[MODEL 2] Training XGBoost Classifier (native categoricals)...")
    print("=" * 70)
    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        enable_categorical=True,
        max_cat_to_onehot=16,
        random_state=42,
        tree_method="hist",
        n_jobs=-1,
    )
    xgb_model.fit(X_train_xgb, y_train_arr)
    xgb_val_probs = xgb_model.predict_proba(X_val_xgb)[:, 1]
    xgb_test_probs = xgb_model.predict_proba(X_test_xgb)[:, 1]
    xgb_val_metrics = _metrics(y_val_arr, xgb_val_probs, "XGBoost (Cost-Sensitive)")
    xgb_test_metrics = _metrics(y_test_arr, xgb_test_probs, "XGBoost (Cost-Sensitive)")
    benchmark_results.append(xgb_test_metrics)
    candidates["XGBoost"] = (
        xgb_model,
        xgb_val_probs,
        xgb_test_probs,
        xgb_val_metrics,
        xgb_test_metrics,
    )
    print(
        f"XGBoost Val PR-AUC: {xgb_val_metrics['pr_auc']:.4f} | "
        f"Test PR-AUC: {xgb_test_metrics['pr_auc']:.4f} | Test ROC-AUC: {xgb_test_metrics['roc_auc']:.4f}"
    )

    print("\n" + "=" * 70)
    print("[MODEL 3] Training LightGBM Classifier...")
    print("=" * 70)
    lgbm_model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=50,
        scale_pos_weight=float(np.sqrt(scale_pos_weight)),
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        verbose=-1,
        n_jobs=-1,
    )
    lgbm_model.fit(X_train, y_train_arr, categorical_feature=categorical)
    lgbm_val_probs = lgbm_model.predict_proba(X_val)[:, 1]
    lgbm_test_probs = lgbm_model.predict_proba(X_test)[:, 1]
    lgbm_val_metrics = _metrics(y_val_arr, lgbm_val_probs, "LightGBM (Cost-Sensitive)")
    lgbm_test_metrics = _metrics(y_test_arr, lgbm_test_probs, "LightGBM (Cost-Sensitive)")
    benchmark_results.append(lgbm_test_metrics)
    candidates["LightGBM"] = (
        lgbm_model,
        lgbm_val_probs,
        lgbm_test_probs,
        lgbm_val_metrics,
        lgbm_test_metrics,
    )
    print(
        f"LightGBM Val PR-AUC: {lgbm_val_metrics['pr_auc']:.4f} | "
        f"Test PR-AUC: {lgbm_test_metrics['pr_auc']:.4f} | Test ROC-AUC: {lgbm_test_metrics['roc_auc']:.4f}"
    )

    # -------------------------------------------------------------
    # Champion selection on VALIDATION PR-AUC (test stays untouched).
    # -------------------------------------------------------------
    champion_name = max(candidates, key=lambda name: candidates[name][3]["pr_auc"])
    champion_model, champ_val_raw, champ_test_raw, champ_val_metrics, champ_test_metrics = (
        candidates[champion_name]
    )

    benchmark_results.sort(key=lambda row: row["pr_auc"], reverse=True)
    for rank, row in enumerate(benchmark_results, start=1):
        row["rank"] = rank

    runner_up = benchmark_results[1]["pr_auc"] if len(benchmark_results) > 1 else 0.0
    champion_margin = round(float(champ_test_metrics["pr_auc"]) - float(runner_up), 4)
    base_rate = float(y_test_arr.mean())
    assert champ_test_metrics["pr_auc"] > base_rate, (
        f"Champion PR-AUC {champ_test_metrics['pr_auc']} does not beat the "
        f"{base_rate:.3f} base rate; the scores are probably inverted."
    )
    print(
        f"\n>>> Champion (selected on val PR-AUC={champ_val_metrics['pr_auc']:.4f}): "
        f"{champion_name} (Test PR-AUC: {champ_test_metrics['pr_auc']:.4f} | "
        f"ROC-AUC: {champ_test_metrics['roc_auc']:.4f} | margin over runner-up: {champion_margin:+.4f})"
    )

    # -------------------------------------------------------------
    # Post-hoc Isotonic Calibration on VALIDATION, evaluated on TEST
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[STEP 3] Fitting Isotonic Calibrator on Validation Split...")
    print("=" * 70)
    calibrator = IsotonicCalibrator.fit(champ_val_raw, y_val_arr)
    champ_val_cal = calibrator.transform(champ_val_raw)
    champ_test_cal = calibrator.transform(champ_test_raw)

    calibration_raw = calibration_report(y_test_arr, champ_test_raw)
    calibration = calibration_report(y_test_arr, champ_test_cal)
    calibrated_test_metrics = _metrics(y_test_arr, champ_test_cal, f"{champion_name} (Calibrated)")
    print(
        f"Test Calibration (raw -> calibrated): "
        f"Brier {calibration_raw['brier']:.4f} -> {calibration['brier']:.4f} | "
        f"ECE {calibration_raw['expected_calibration_error']:.4f} -> {calibration['expected_calibration_error']:.4f}"
    )

    print("\n" + "=" * 70)
    print("[STEP 4] Optimizing Decision Threshold on Validation via Cost-Utility...")
    print("=" * 70)
    cost_opt = CostUtilityOptimizer(CostMatrix())
    val_best_metrics, _ = cost_opt.find_optimal_threshold(
        y_true=y_val_arr,
        y_prob=champ_val_cal,
        amounts=val_amounts,
    )
    optimal_th = val_best_metrics["threshold"]

    # Evaluate the validation-chosen threshold on the untouched test split.
    test_at_opt = cost_opt.evaluate_threshold(y_test_arr, champ_test_cal, test_amounts, optimal_th)
    default_cost = cost_opt.evaluate_threshold(y_test_arr, champ_test_cal, test_amounts, 0.50)[
        "total_financial_loss"
    ]
    test_savings = round(default_cost - test_at_opt["total_financial_loss"], 2)
    _, threshold_curve = cost_opt.find_optimal_threshold(
        y_true=y_test_arr,
        y_prob=champ_test_cal,
        amounts=test_amounts,
    )
    print(f"Val-Optimal Threshold: {optimal_th:.3f}")
    print(f"Test Loss @ Default 0.50: ${default_cost:,.2f}")
    print(f"Test Loss @ Val-Optimal {optimal_th:.3f}: ${test_at_opt['total_financial_loss']:,.2f}")
    print(f"Test Dollar Savings over Default: ${test_savings:,.2f}")

    reviewed = int(test_at_opt["true_positives"] + test_at_opt["false_positives"])
    positives = int(test_at_opt["true_positives"] + test_at_opt["false_negatives"])
    approve_th, _ = serving_thresholds(optimal_th)
    operations = {
        "serving_thresholds": {"approve": approve_th, "decline": optimal_th},
        "review_share_of_traffic": round(reviewed / len(y_test_arr), 6),
        "reviews_per_1000_transactions": round(reviewed / len(y_test_arr) * 1000, 1),
        "precision_at_threshold": round(test_at_opt["true_positives"] / reviewed, 4)
        if reviewed
        else 0.0,
        "recall_at_threshold": round(test_at_opt["true_positives"] / positives, 4)
        if positives
        else 0.0,
        "fraud_dollars_prevented": test_at_opt["fraud_dollars_prevented"],
        "missed_fraud_dollars": test_at_opt["missed_fraud_dollar_loss"],
        "false_positive_cost": test_at_opt["false_positive_friction_cost"],
        "total_financial_loss": test_at_opt["total_financial_loss"],
        "dollar_savings_over_default": test_savings,
        "cost_assumptions": asdict(cost_opt.costs),
    }
    print(
        f"Serving thresholds: approve < {approve_th:.3f} | review < {optimal_th:.3f} | "
        f"{operations['reviews_per_1000_transactions']:.1f} reviews per 1,000 transactions"
    )

    print("\n" + "=" * 70)
    print("[STEP 5] Initializing TreeSHAP Explainer...")
    print("=" * 70)
    shap_explainer = FraudShapExplainer(
        model=champion_model, feature_names=pipeline.feature_columns
    )
    shap_explainer.attach_categories(pipeline.categories)
    sample_exp = shap_explainer.explain_transaction(
        X_test.iloc[0].to_numpy(), fraud_prob=float(champ_test_cal[0])
    )
    print("Sample SHAP Top Risk Factors:")
    for rf in sample_exp.top_risk_factors[:3]:
        print(f"  - {rf['reason_code']}")

    print("\n" + "=" * 70)
    print("[STEP 6] Serializing Production Artifacts...")
    print("=" * 70)
    model_path = os.path.join(output_dir, "fraud_detector_lgbm.pkl")
    pipeline_path = os.path.join(output_dir, "feature_pipeline.pkl")
    explainer_path = os.path.join(output_dir, "shap_explainer.pkl")
    metadata_path = os.path.join(output_dir, "metadata.json")
    sample_path = os.path.join(output_dir, "stream_sample.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(champion_model, f)
    save_pipeline(pipeline, pipeline_path)
    with open(explainer_path, "wb") as f:
        pickle.dump(shap_explainer, f)
    # Demo stream replays real feature vectors (including real frauds) instead of
    # inventing 400 columns. Only the transaction id is dropped.
    test_df.drop(columns=[c for c in (ID_COL,) if c in test_df.columns]).sample(
        n=min(2000, len(test_df)), random_state=42
    ).to_pickle(sample_path)

    metadata = {
        "model_version": "2.2.0",
        "champion_algorithm": champion_name,
        "selection_split": "validation (middle 15% of TransactionDT)",
        "champion_margin_over_runner_up": champion_margin,
        "dataset": "IEEE-CIS Fraud Detection (train_transaction + train_identity)",
        "split_method": "time (65% train / 15% val / 20% test by TransactionDT)",
        "dataset_size": len(train_df) + len(val_df) + len(test_df),
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
        "fraud_rate": round(float(np.concatenate([y_train_arr, y_val_arr, y_test_arr]).mean()), 6),
        "test_fraud_rate": round(float(y_test_arr.mean()), 6),
        "pr_auc": champ_test_metrics["pr_auc"],
        "roc_auc": champ_test_metrics["roc_auc"],
        "calibrated_pr_auc": calibrated_test_metrics["pr_auc"],
        "recall_at_top_1_pct_volume": champ_test_metrics["recall_at_top_1_pct_volume"],
        "precision_at_top_1_pct_volume": champ_test_metrics["precision_at_top_1_pct_volume"],
        "recall_at_90_precision": champ_test_metrics["recall_at_90_precision"],
        "calibration_raw": calibration_raw,
        "calibration": calibration,
        "calibrator": calibrator.to_dict(),
        "default_threshold": 0.5,
        "optimal_threshold": optimal_th,
        "dollar_savings_over_default": test_savings,
        "operations": operations,
        "benchmark_comparison": benchmark_results,
        "threshold_curve": threshold_curve,
        "pr_curve": compute_pr_curve(y_test_arr, champ_test_cal),
        "feature_names": pipeline.feature_columns,
        "categorical_features": pipeline.model_categorical_columns,
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved model to: {model_path}")
    print(f"Saved pipeline to: {pipeline_path}")
    print("\n[DONE] Training and Serialization Complete!")
    return metadata


if __name__ == "__main__":
    train_and_evaluate_all()
