"""Final evaluation of the trained pipeline on the untouched 20% test set.

Generates:
- Final classification & probability calibration metrics
- Comparison against the baseline Logistic Regression model
- Confusion matrix, ROC curve, PR curve, calibration curve, and SHAP summary figures
- All-customer risk segmentation file (`data/processed/customer_predictions.csv`)
- Updated `models/model_metadata.json` and `data/processed/evaluation_results.json`

Usage:
    python scripts/evaluate_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    ID_COLUMN,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
    TARGET_COLUMN,
)
from app.services.evaluation import (
    classify_risk_batch,
    compute_calibration_data,
    compute_classification_metrics,
    evaluate_thresholds,
)
from app.services.explainability import ChurnExplainer
from app.services.preprocessing import encode_target, prepare_feature_matrix


def save_evaluation_figures(
    y_test: np.ndarray,
    prob_selected: np.ndarray,
    prob_baseline: np.ndarray,
    selected_name: str,
    threshold: float,
    cal_selected: Dict[str, Any],
    cal_baseline: Dict[str, Any],
    figures_dir: Path,
) -> None:
    """Create crisp Matplotlib evaluation plots for reports and README."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 140})

    # 1. Confusion Matrix (at selected threshold vs default 0.50)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, thr, title in zip(
        axes,
        [0.50, threshold],
        [f"{selected_name}\nDefault Threshold = 0.50", f"{selected_name}\nTuned Threshold = {threshold:.2f}"],
    ):
        m = compute_classification_metrics(y_test, prob_selected, threshold=thr)
        cm = m["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: No", "Pred: Yes"])
        ax.set_yticklabels(["Actual: No", "Actual: Yes"])
        ax.set_title(title, fontsize=11, fontweight="bold")
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val = mat[i, j]
                color = "white" if val > mat.max() * 0.55 else "#1e293b"
                ax.text(j, i, f"{labels[i][j]}\n{val}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # 2. ROC Curve, PR Curve, Calibration Curve
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # ROC
    fpr_sel, tpr_sel, _ = roc_curve(y_test, prob_selected)
    fpr_base, tpr_base, _ = roc_curve(y_test, prob_baseline)
    m_sel = compute_classification_metrics(y_test, prob_selected, threshold=threshold)
    m_base = compute_classification_metrics(y_test, prob_baseline, threshold=0.50)

    axes[0].plot(fpr_sel, tpr_sel, label=f"{selected_name} (AUC={m_sel['roc_auc']:.3f})", lw=2.2, color="#2563eb")
    axes[0].plot(fpr_base, tpr_base, label=f"LogReg Baseline (AUC={m_base['roc_auc']:.3f})", lw=1.8, linestyle="--", color="#64748b")
    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.5, label="Random (0.500)")
    axes[0].set_title("ROC Curve (Test Set)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # PR
    prec_sel, rec_sel, _ = precision_recall_curve(y_test, prob_selected)
    prec_base, rec_base, _ = precision_recall_curve(y_test, prob_baseline)
    churn_rate = y_test.mean()

    axes[1].plot(rec_sel, prec_sel, label=f"{selected_name} (AP={m_sel['pr_auc']:.3f})", lw=2.2, color="#0d9488")
    axes[1].plot(rec_base, prec_base, label=f"LogReg Baseline (AP={m_base['pr_auc']:.3f})", lw=1.8, linestyle="--", color="#64748b")
    axes[1].axhline(churn_rate, color="#94a3b8", linestyle=":", label=f"No-Skill ({churn_rate:.3f})")
    axes[1].set_title("Precision-Recall Curve (Test Set)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)
    axes[1].grid(alpha=0.25)

    # Calibration
    axes[2].plot(
        cal_selected["mean_predicted_probability"],
        cal_selected["fraction_of_positives"],
        marker="o",
        lw=2.0,
        color="#ea580c",
        label=f"{selected_name} (Brier={cal_selected['brier_score']:.3f})",
    )
    axes[2].plot(
        cal_baseline["mean_predicted_probability"],
        cal_baseline["fraction_of_positives"],
        marker="s",
        lw=1.6,
        linestyle="--",
        color="#64748b",
        label=f"LogReg Baseline (Brier={cal_baseline['brier_score']:.3f})",
    )
    axes[2].plot([0, 1], [0, 1], "k:", alpha=0.5, label="Perfectly calibrated")
    axes[2].set_title("Calibration Curve (Test Set)", fontweight="bold")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Churn Fraction")
    axes[2].legend(loc="upper left", fontsize=8.5)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(figures_dir / "model_evaluation_curves.png", bbox_inches="tight")
    plt.close(fig)


def save_shap_figures(
    pipeline: Any,
    bg_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    figures_dir: Path,
) -> pd.DataFrame:
    """Compute SHAP global importance and save beeswarm + bar plots."""
    explainer = ChurnExplainer(pipeline, bg_df)
    shap_matrix, base_value, X_transformed, feat_names = explainer.explain_dataframe(sample_df)

    # Summary beeswarm plot
    plt.figure(figsize=(9.5, 6.2))
    shap.summary_plot(
        shap_matrix,
        features=X_transformed,
        feature_names=feat_names,
        max_display=15,
        show=False,
    )
    plt.title("SHAP Summary Plot — Impact on Churn Model Output", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_summary.png", dpi=140, bbox_inches="tight")
    plt.close()

    # Global mean(|SHAP|) bar plot
    imp_df = explainer.global_importance(sample_df, top_n=15)
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    imp_sorted = imp_df.sort_values("mean_abs_shap", ascending=True)
    colors = ["#dc2626" if v >= 0 else "#2563eb" for v in imp_sorted["mean_shap"]]
    ax.barh(imp_sorted["feature"], imp_sorted["mean_abs_shap"], color="#2563eb", alpha=0.88)
    ax.set_xlabel("Mean |SHAP Value| (average magnitude of impact on model log-odds)")
    ax.set_title("Global Feature Importance (Top 15 Features)", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "shap_global_importance.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Single example high-risk customer waterfall
    probs = pipeline.predict_proba(prepare_feature_matrix(sample_df))[:, 1]
    idx_high = int(np.argmax(probs))
    row_exp = explainer.explain_single(sample_df.iloc[[idx_high]], top_n=10)
    top_df = pd.DataFrame(row_exp.top_contributors).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bar_colors = ["#dc2626" if v >= 0 else "#0d9488" for v in top_df["shap_value"]]
    labels = [f"{r['feature']} = {r['value']}" for _, r in top_df.iterrows()]
    ax.barh(labels, top_df["shap_value"], color=bar_colors)
    ax.axvline(0, color="#334155", lw=1)
    ax.set_xlabel("SHAP Contribution (+ increases churn risk, - decreases churn risk)")
    ax.set_title(
        f"Example Individual Explanation (Predicted Churn Prob: {row_exp.prediction_logit_or_prob:.1%})",
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "shap_individual_example.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    return imp_df


def main() -> int:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python scripts/train_model.py` first."
        )

    with METADATA_PATH.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    selected_name = metadata["model_name"]
    threshold = float(metadata["decision_threshold"])
    risk_med = float(metadata.get("risk_thresholds", {}).get("medium", RISK_MEDIUM_THRESHOLD))
    risk_high = float(metadata.get("risk_thresholds", {}).get("high", RISK_HIGH_THRESHOLD))

    pipeline = joblib.load(MODEL_PATH)
    baseline_pipe = joblib.load(MODELS_DIR / "baseline_logreg_pipeline.joblib")
    bg_df = pd.read_csv(MODELS_DIR / "shap_background.csv")

    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_split.csv")
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_split.csv")
    full_df = pd.concat([train_df.assign(split="train"), test_df.assign(split="test")], ignore_index=True)

    X_test = prepare_feature_matrix(test_df)
    y_test = encode_target(test_df[TARGET_COLUMN])

    prob_selected = pipeline.predict_proba(X_test)[:, 1]
    prob_baseline = baseline_pipe.predict_proba(X_test)[:, 1]

    metrics_selected_tuned = compute_classification_metrics(y_test, prob_selected, threshold=threshold)
    metrics_selected_050 = compute_classification_metrics(y_test, prob_selected, threshold=0.50)
    metrics_baseline_050 = compute_classification_metrics(y_test, prob_baseline, threshold=0.50)

    cal_selected = compute_calibration_data(y_test, prob_selected, n_bins=10)
    cal_baseline = compute_calibration_data(y_test, prob_baseline, n_bins=10)

    # Save illustrative threshold table on test set (for reporting only; NOT used to pick threshold)
    test_thr_df = evaluate_thresholds(y_test, prob_selected, thresholds=[0.30, 0.40, 0.50, 0.60, threshold])
    test_thr_df = test_thr_df.drop_duplicates(subset=["threshold"]).sort_values("threshold").reset_index(drop=True)
    test_thr_df.to_csv(PROCESSED_DATA_DIR / "test_threshold_report.csv", index=False)

    # Save figures
    figures_dir = REPORTS_DIR / "figures"
    save_evaluation_figures(
        y_test=y_test,
        prob_selected=prob_selected,
        prob_baseline=prob_baseline,
        selected_name=selected_name,
        threshold=threshold,
        cal_selected=cal_selected,
        cal_baseline=cal_baseline,
        figures_dir=figures_dir,
    )

    # Save SHAP global importance & figures using test set slice (no training memorization)
    shap_sample = test_df.sample(n=min(400, len(test_df)), random_state=42)
    shap_imp_df = save_shap_figures(pipeline, bg_df, shap_sample, figures_dir)
    shap_imp_df.to_csv(PROCESSED_DATA_DIR / "shap_global_importance.csv", index=False)

    # Score full dataset strictly for dashboard analytics visualization (labeled train vs test!)
    X_full = prepare_feature_matrix(full_df)
    full_probs = pipeline.predict_proba(X_full)[:, 1]
    preds_df = full_df.copy()
    preds_df["churn_probability"] = np.round(full_probs, 4)
    preds_df["risk_category"] = classify_risk_batch(
        full_probs, medium_threshold=risk_med, high_threshold=risk_high
    )
    preds_df["predicted_churn"] = full_probs >= threshold
    preds_df.to_csv(PROCESSED_DATA_DIR / "customer_predictions.csv", index=False)

    # Test-set risk tier breakdown
    test_tiers = classify_risk_batch(
        prob_selected, medium_threshold=risk_med, high_threshold=risk_high
    )
    tier_df = pd.DataFrame({"risk_category": test_tiers, "actual_churn": y_test})
    test_risk_summary = (
        tier_df.groupby("risk_category")["actual_churn"]
        .agg(count="count", actual_churners="sum", actual_churn_rate="mean")
        .reindex(["Low", "Medium", "High"])
        .fillna(0)
        .reset_index()
    )
    test_risk_summary["actual_churn_rate"] = test_risk_summary["actual_churn_rate"].round(4)

    evaluation_results = {
        "selected_model": selected_name,
        "decision_threshold": threshold,
        "risk_thresholds": {"medium": risk_med, "high": risk_high},
        "test_set_size": int(len(y_test)),
        "test_actual_churn_rate": round(float(y_test.mean()), 4),
        "selected_model_at_tuned_threshold": metrics_selected_tuned,
        "selected_model_at_050": metrics_selected_050,
        "baseline_logreg_at_050": metrics_baseline_050,
        "calibration_selected": cal_selected,
        "calibration_baseline": cal_baseline,
        "test_risk_segmentation": test_risk_summary.to_dict(orient="records"),
        "top_shap_features": shap_imp_df.head(10).to_dict(orient="records"),
    }

    eval_path = PROCESSED_DATA_DIR / "evaluation_results.json"
    with eval_path.open("w", encoding="utf-8") as fh:
        json.dump(evaluation_results, fh, indent=2)

    # Update model metadata with final test metrics
    metadata["test_metrics"] = {
        "at_tuned_threshold": metrics_selected_tuned,
        "at_default_050": metrics_selected_050,
        "baseline_logreg_at_050": metrics_baseline_050,
        "calibration": cal_selected,
    }
    metadata["test_risk_segmentation"] = test_risk_summary.to_dict(orient="records")
    with METADATA_PATH.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print("\n=== FINAL TEST SET EVALUATION ===")
    print(f"Selected Model          : {selected_name}")
    print(f"Tuned Threshold (CV)    : {threshold:.2f}")
    print(f"Test Set Size           : {len(y_test)} (actual churners: {int(y_test.sum())}, {y_test.mean():.2%})")
    print("\n[Selected Model @ Tuned Threshold]")
    print(json.dumps({k: v for k, v in metrics_selected_tuned.items() if k != "classification_report"}, indent=2))
    print("\n[Selected Model @ 0.50]")
    print(json.dumps({k: v for k, v in metrics_selected_050.items() if k != "classification_report"}, indent=2))
    print("\n[Baseline LogReg @ 0.50]")
    print(json.dumps({k: v for k, v in metrics_baseline_050.items() if k != "classification_report"}, indent=2))
    print("\n[Test Risk Segmentation]")
    print(test_risk_summary.to_string(index=False))
    print("\n[Top 10 Global SHAP Features]")
    print(shap_imp_df.head(10).to_string(index=False))
    print(f"\nSaved evaluation JSON to: {eval_path}")
    print(f"Saved figures to        : {figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
