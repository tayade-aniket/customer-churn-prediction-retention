"""Leakage-free model training, imbalance comparison, CV selection, and threshold tuning.

Workflow:
1. Validate and load dataset.
2. Create stratified 80/20 train/test split (fixed seed). Hold out test set completely.
3. Run automated data leakage audit checks and save results.
4. Compare candidate models and imbalance strategies with 5-fold Stratified CV on TRAIN ONLY.
5. Tune classification threshold using out-of-fold probabilities on TRAIN ONLY.
6. Fit the selected final pipeline on full training set and save artifacts.

Usage:
    python scripts/train_model.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    CV_FOLDS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
    TARGET_COLUMN,
    TEST_SIZE,
)
from app.services.evaluation import evaluate_thresholds
from app.services.preprocessing import (
    build_preprocessor,
    create_stratified_split,
)
from app.utils.validation import load_raw_data, validate_dataset


def build_candidate_models(scale_pos_weight: float) -> Dict[str, Any]:
    """Define baseline and comparison pipelines evaluated on identical CV folds."""
    return {
        "LogReg (Baseline)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        "LogReg (Class Weight Balanced)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        "LogReg (SMOTE in CV)": ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        "Random Forest (Balanced)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost (Original)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=3,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=2.0,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost (Weighted)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=3,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=2.0,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def run_leakage_audit_checks(
    df_typed: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    id_train: pd.Series,
    id_test: pd.Series,
) -> Dict[str, Any]:
    """Run automated programmatic checks for common data leakage sources."""
    id_overlap = len(set(id_train).intersection(set(id_test)))

    # Check exact duplicate feature rows (excluding ID and target) across split
    train_hashes = pd.util.hash_pandas_object(X_train.fillna("__NA__"), index=False)
    test_hashes = pd.util.hash_pandas_object(X_test.fillna("__NA__"), index=False)
    feature_overlap_count = int(test_hashes.isin(set(train_hashes)).sum())

    # Full-dataset duplicate feature count
    all_features = df_typed[FEATURE_COLUMNS].fillna("__NA__")
    dup_feature_rows_total = int(all_features.duplicated(keep=False).sum())

    return {
        "customer_id_in_features": ID_COLUMN in FEATURE_COLUMNS,
        "target_in_features": TARGET_COLUMN in FEATURE_COLUMNS,
        "customer_id_overlap_train_test": id_overlap,
        "exact_feature_row_overlap_in_test": feature_overlap_count,
        "duplicate_feature_rows_total_in_dataset": dup_feature_rows_total,
        "total_rows": int(len(df_typed)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "missing_total_charges_in_train": int(X_train["TotalCharges"].isna().sum()),
        "missing_total_charges_in_test": int(X_test["TotalCharges"].isna().sum()),
        "preprocessor_fitted_inside_pipeline": True,
        "smote_applied_inside_cv_only": True,
        "threshold_tuned_on_train_oof_only": True,
    }


def select_best_model(comparison_df: pd.DataFrame) -> str:
    """Select final model using balanced CV criteria (PR-AUC, ROC-AUC, Brier, interpretability).

    For churn prediction with ~26.5% positive rate, PR-AUC and ROC-AUC measure
    ranking quality reliably, while Brier score verifies probability quality.
    If two models are nearly tied in ROC-AUC and PR-AUC (within 0.005), prefer
    the simpler / better-calibrated Logistic Regression baseline for interpretability.
    """
    best_row = comparison_df.sort_values(
        by=["cv_roc_auc", "cv_pr_auc", "cv_brier_score"],
        ascending=[False, False, True],
    ).iloc[0]
    best_name = str(best_row["model"])

    # Check if LogReg (Baseline) is within 0.005 ROC-AUC and better calibrated
    baseline_matches = comparison_df[comparison_df["model"] == "LogReg (Baseline)"]
    if not baseline_matches.empty and best_name != "LogReg (Baseline)":
        base = baseline_matches.iloc[0]
        auc_gap = float(best_row["cv_roc_auc"]) - float(base["cv_roc_auc"])
        pr_gap = float(best_row["cv_pr_auc"]) - float(base["cv_pr_auc"])
        if auc_gap <= 0.005 and pr_gap <= 0.005 and float(base["cv_brier_score"]) <= float(best_row["cv_brier_score"]):
            return "LogReg (Baseline)"

    return best_name


def select_business_threshold(threshold_df: pd.DataFrame) -> float:
    """Choose a decision threshold on out-of-fold validation predictions.

    Strategy: Maximize F1-score among thresholds that keep recall >= 0.65,
    catching most at-risk customers while avoiding excessive false alarms.
    Falls back to highest overall F1 if no threshold meets recall >= 0.65.
    """
    eligible = threshold_df[threshold_df["recall"] >= 0.65]
    pool = eligible if not eligible.empty else threshold_df
    best_idx = pool["f1"].idxmax()
    return float(pool.loc[best_idx, "threshold"])


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & validate dataset
    df_raw = load_raw_data(RAW_DATA_PATH)
    report, df_typed = validate_dataset(df_raw, require_target=True)
    if not report.is_valid:
        raise ValueError(f"Dataset validation failed with errors: {report.errors}")

    # 2. Stratified 80/20 split (test set untouched until evaluate_model.py)
    X_train, X_test, y_train, y_test, id_train, id_test = create_stratified_split(
        df_typed, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Save splits for reproducible evaluation & leakage audit
    train_out = X_train.copy()
    train_out.insert(0, ID_COLUMN, id_train)
    train_out[TARGET_COLUMN] = np.where(y_train == 1, "Yes", "No")
    train_out.to_csv(PROCESSED_DATA_DIR / "train_split.csv", index=False)

    test_out = X_test.copy()
    test_out.insert(0, ID_COLUMN, id_test)
    test_out[TARGET_COLUMN] = np.where(y_test == 1, "Yes", "No")
    test_out.to_csv(PROCESSED_DATA_DIR / "test_split.csv", index=False)

    print(
        f"Split complete: Train={len(X_train)} (churn rate={y_train.mean():.4f}), "
        f"Test={len(X_test)} (churn rate={y_test.mean():.4f})"
    )

    # 3. Leakage audit checks
    leakage_checks = run_leakage_audit_checks(df_typed, X_train, X_test, id_train, id_test)
    with (PROCESSED_DATA_DIR / "leakage_checks.json").open("w", encoding="utf-8") as fh:
        json.dump(leakage_checks, fh, indent=2)
    print(f"Leakage checks: {json.dumps(leakage_checks, indent=2)}")

    # 4. 5-fold Stratified CV on TRAIN ONLY
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos
    candidates = build_candidate_models(scale_pos_weight=scale_pos_weight)

    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "neg_brier": "neg_brier_score",
    }

    cv_rows: List[Dict[str, Any]] = []
    print(f"\nRunning {CV_FOLDS}-fold Stratified CV on training set only...")
    for name, pipe in candidates.items():
        t0 = time.perf_counter()
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )
        elapsed = time.perf_counter() - t0
        row = {
            "model": name,
            "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
            "cv_pr_auc": round(float(scores["test_pr_auc"].mean()), 4),
            "cv_pr_auc_std": round(float(scores["test_pr_auc"].std()), 4),
            "cv_f1_at_050": round(float(scores["test_f1"].mean()), 4),
            "cv_precision_at_050": round(float(scores["test_precision"].mean()), 4),
            "cv_recall_at_050": round(float(scores["test_recall"].mean()), 4),
            "cv_brier_score": round(float(-scores["test_neg_brier"].mean()), 4),
            "cv_fit_time_sec": round(elapsed, 2),
        }
        cv_rows.append(row)
        print(
            f"  {name:<32} | ROC-AUC={row['cv_roc_auc']:.4f} | PR-AUC={row['cv_pr_auc']:.4f} | "
            f"F1={row['cv_f1_at_050']:.4f} | Recall={row['cv_recall_at_050']:.4f} | "
            f"Brier={row['cv_brier_score']:.4f} | Time={row['cv_fit_time_sec']:.2f}s"
        )

    comparison_df = pd.DataFrame(cv_rows)
    comparison_df.to_csv(PROCESSED_DATA_DIR / "cv_model_comparison.csv", index=False)

    # 5. Select winning model from CV results
    selected_name = select_best_model(comparison_df)
    print(f"\nSelected final model from CV: {selected_name}")

    # 6. Out-of-fold probabilities on TRAIN ONLY for threshold tuning
    selected_pipe = candidates[selected_name]
    oof_probs = cross_val_predict(
        selected_pipe,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    # Also store baseline OOF stats for comparison
    oof_summary = {
        "roc_auc": round(float(roc_auc_score(y_train, oof_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_train, oof_probs)), 4),
        "brier_score": round(float(brier_score_loss(y_train, oof_probs)), 4),
        "f1_at_050": round(float(f1_score(y_train, (oof_probs >= 0.5).astype(int))), 4),
        "precision_at_050": round(float(precision_score(y_train, (oof_probs >= 0.5).astype(int))), 4),
        "recall_at_050": round(float(recall_score(y_train, (oof_probs >= 0.5).astype(int))), 4),
    }

    threshold_grid = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    val_threshold_df = evaluate_thresholds(y_train, oof_probs, thresholds=threshold_grid)
    val_threshold_df.to_csv(PROCESSED_DATA_DIR / "val_threshold_tuning.csv", index=False)

    chosen_threshold = select_business_threshold(val_threshold_df)
    print("\nValidation (OOF) threshold tuning table:")
    print(val_threshold_df.to_string(index=False))
    print(f"\nSelected decision threshold (from OOF train data only): {chosen_threshold:.2f}")

    # Save OOF predictions for inspection
    oof_df = pd.DataFrame(
        {
            ID_COLUMN: id_train,
            "actual_churn": y_train,
            "oof_churn_probability": np.round(oof_probs, 4),
        }
    )
    oof_df.to_csv(PROCESSED_DATA_DIR / "train_oof_predictions.csv", index=False)

    # 7. Refit selected pipeline AND baseline Logistic Regression on full 80% training set
    # NOTE: If the selected pipeline uses SMOTE (ImbPipeline), save it as-is;
    # Scikit-learn / imblearn automatically skips SMOTE during predict/predict_proba!
    selected_pipe.fit(X_train, y_train)
    joblib.dump(selected_pipe, MODEL_PATH)

    baseline_pipe = build_candidate_models(scale_pos_weight=scale_pos_weight)["LogReg (Baseline)"]
    baseline_pipe.fit(X_train, y_train)
    joblib.dump(baseline_pipe, MODELS_DIR / "baseline_logreg_pipeline.joblib")

    # Save stratified SHAP background sample from X_train ONLY (no test data!)
    bg_sample_df, _ = (
        X_train.copy(),
        None,
    )
    bg_sample_df["_target"] = y_train
    bg_size = min(200, len(bg_sample_df))
    bg_frac = bg_size / len(bg_sample_df)
    bg_parts = [
        grp.sample(n=max(1, int(round(len(grp) * bg_frac))), random_state=RANDOM_STATE)
        for _, grp in bg_sample_df.groupby("_target")
    ]
    shap_bg = pd.concat(bg_parts, ignore_index=True).drop(columns=["_target"])
    shap_bg.to_csv(MODELS_DIR / "shap_background.csv", index=False)

    # Save metadata JSON (test_metrics populated by scripts/evaluate_model.py)
    metadata = {
        "model_name": selected_name,
        "version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "scale_pos_weight": round(float(scale_pos_weight), 4),
        "decision_threshold": chosen_threshold,
        "risk_thresholds": {
            "medium": RISK_MEDIUM_THRESHOLD,
            "high": RISK_HIGH_THRESHOLD,
        },
        "features_used": FEATURE_COLUMNS,
        "excluded_columns": [ID_COLUMN, TARGET_COLUMN],
        "validation_metrics": oof_summary,
        "cv_comparison": cv_rows,
        "test_metrics": {},
        "disclaimer": (
            "Predictions represent estimated churn probabilities based on historical "
            "customer attributes in a static snapshot, not guaranteed future outcomes."
        ),
    }
    with METADATA_PATH.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print(f"\nSaved final model pipeline to : {MODEL_PATH}")
    print(f"Saved baseline pipeline to    : {MODELS_DIR / 'baseline_logreg_pipeline.joblib'}")
    print(f"Saved SHAP background sample  : {MODELS_DIR / 'shap_background.csv'} ({len(shap_bg)} rows)")
    print(f"Saved metadata to             : {METADATA_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
