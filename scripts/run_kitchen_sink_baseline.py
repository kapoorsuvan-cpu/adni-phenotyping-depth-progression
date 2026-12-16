#!/usr/bin/env python3
"""All-at-once ("kitchen sink") sensitivity analysis for the ADNI cohort.

This analysis complements, but does not replace, the prespecified cumulative
phenotyping ladder in ``run_final_analysis.py``. It gives every model the same
full predictor matrix at the outset, compares linear and nonlinear algorithms
under identical outer folds, and estimates held-out permutation importance.

Important interpretation notes
------------------------------
* The L2-logistic kitchen-sink model is mathematically the same specification
  as step 9 of the original cumulative analysis. Reproducing step 9 is a useful
  implementation check, not a new independent result.
* Permutation importance is predictive, conditional, and model-specific. It is
  not a causal effect or a claim that a variable is independently important.
* Correlated predictors can share or mask importance. Domain-level block
  permutation is therefore reported alongside individual-feature importance.
* Selecting the best model from the same internal cross-validation results is
  exploratory. External validation is still required before clinical use.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import run_final_analysis as core


MODEL_LABELS = {
    "l2_logistic": "L2 logistic regression",
    "elastic_net_logistic": "Elastic-net logistic regression",
    "hist_gradient_boosting": "Histogram gradient boosting",
}


def linear_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="median",
                                add_indicator=True,
                                keep_empty_features=True,
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                slice(0, None),
            )
        ]
    )


def tree_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "num",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True,
                ),
                slice(0, None),
            )
        ]
    )


def model_specs() -> dict[str, tuple[Pipeline, dict[str, list[object]]]]:
    """Return prespecified all-at-once model families and tuning grids."""
    l2 = Pipeline(
        [
            ("prep", linear_preprocessor()),
            (
                "model",
                LogisticRegression(
                    l1_ratio=0.0,
                    solver="lbfgs", tol=1e-7,
                    max_iter=3_000,
                    random_state=core.SEED,
                ),
            ),
        ]
    )
    elastic = Pipeline(
        [
            ("prep", linear_preprocessor()),
            (
                "model",
                LogisticRegression(
                    solver="saga",
                    max_iter=6_000,
                    random_state=core.SEED,
                ),
            ),
        ]
    )
    boosting = Pipeline(
        [
            ("prep", tree_preprocessor()),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    early_stopping=False,
                    random_state=core.SEED,
                ),
            ),
        ]
    )
    return {
        "l2_logistic": (l2, {"model__C": core.C_GRID}),
        "elastic_net_logistic": (
            elastic,
            {
                "model__C": [0.01, 0.03, 0.1, 0.3],
                "model__l1_ratio": [0.1, 0.5, 0.9],
            },
        ),
        "hist_gradient_boosting": (
            boosting,
            {
                "model__learning_rate": [0.03, 0.06],
                "model__max_leaf_nodes": [7, 15],
                "model__min_samples_leaf": [20, 40],
                "model__l2_regularization": [1.0, 5.0],
            },
        ),
    }


def fit_nested_oof(
    df: pd.DataFrame,
    features: list[str],
    model_key: str,
    estimator: Pipeline,
    param_grid: dict[str, list[object]],
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Fit one model family in fixed nested folds and return OOF predictions."""
    y = df["y_convert_2yr"].astype(int).to_numpy()
    outer = StratifiedKFold(5, shuffle=True, random_state=core.SEED)
    probability = np.full(len(df), np.nan)
    fold_models: list[dict[str, object]] = []
    for fold, (train, test) in enumerate(outer.split(df[features], y), 1):
        inner = StratifiedKFold(4, shuffle=True, random_state=core.SEED + fold)
        search = GridSearchCV(
            estimator,
            param_grid,
            cv=inner,
            scoring="neg_log_loss",
            n_jobs=-1,
            refit=True,
        )
        search.fit(df.iloc[train][features], y[train])
        probability[test] = search.predict_proba(df.iloc[test][features])[:, 1]
        fold_models.append(
            {
                "model_key": model_key,
                "fold": fold,
                "train_index": train,
                "test_index": test,
                "estimator": search.best_estimator_,
                "best_params": search.best_params_,
                "inner_best_neg_log_loss": float(search.best_score_),
            }
        )
    if np.isnan(probability).any():
        raise RuntimeError(f"Missing OOF predictions for {model_key}")
    return probability, fold_models


def metric_row(
    y: np.ndarray,
    probability: np.ndarray,
    model_key: str,
    n_bootstrap: int,
    seed_offset: int,
) -> dict[str, object]:
    pred = probability >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    lo, hi = core.bootstrap_auc(
        y, probability, n=n_bootstrap, seed_offset=seed_offset
    )
    calibration = core.calibration_summary(y, probability)
    return {
        "model_key": model_key,
        "model": MODEL_LABELS[model_key],
        "n": len(y),
        "n_features": np.nan,
        "roc_auc": roc_auc_score(y, probability),
        "roc_auc_ci_low": lo,
        "roc_auc_ci_high": hi,
        "pr_auc": average_precision_score(y, probability),
        "brier_score": brier_score_loss(y, probability),
        "balanced_accuracy_at_0_5": balanced_accuracy_score(y, pred),
        "sensitivity_at_0_5": tp / (tp + fn),
        "specificity_at_0_5": tn / (tn + fp),
        "f1_at_0_5": f1_score(y, pred),
        **{
            key: calibration[key]
            for key in [
                "mean_predicted_risk",
                "observed_event_rate",
                "calibration_intercept",
                "calibration_slope",
            ]
        },
    }


def paired_model_comparisons(
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    n_bootstrap: int,
) -> pd.DataFrame:
    """Compare each sensitivity model with the prespecified L2 baseline."""
    rows = []
    reference = predictions["l2_logistic"]
    for i, model_key in enumerate(
        ["elastic_net_logistic", "hist_gradient_boosting"], 1
    ):
        delta, lo, hi, p_value = core.paired_auc_comparison(
            y,
            predictions[model_key],
            reference,
            n=n_bootstrap,
            seed_offset=2_000 + i,
        )
        rows.append(
            {
                "reference_model": MODEL_LABELS["l2_logistic"],
                "comparison_model": MODEL_LABELS[model_key],
                "delta_roc_auc": delta,
                "delta_ci_low": lo,
                "delta_ci_high": hi,
                "paired_bootstrap_p": p_value,
            }
        )
    out = pd.DataFrame(rows)
    out["paired_bootstrap_fdr_q"] = core.bh_adjust(out["paired_bootstrap_p"])
    return out


def permutation_importance(
    df: pd.DataFrame,
    features: list[str],
    y: np.ndarray,
    baseline_probability: np.ndarray,
    fold_models: list[dict[str, object]],
    blocks: dict[str, list[str]],
    repeats: int,
    seed_offset: int,
) -> pd.DataFrame:
    """Compute block permutation importance on held-out outer-fold rows."""
    baseline_auc = roc_auc_score(y, baseline_probability)
    baseline_pr_auc = average_precision_score(y, baseline_probability)
    rows = []
    for block_number, (block, columns) in enumerate(blocks.items(), 1):
        present = [column for column in columns if column in features]
        if not present:
            continue
        auc_drops = []
        pr_drops = []
        for repeat in range(repeats):
            rng = np.random.default_rng(
                core.SEED + seed_offset + block_number * 10_000 + repeat
            )
            permuted_probability = baseline_probability.copy()
            for fold_info in fold_models:
                test = np.asarray(fold_info["test_index"])
                x_test = df.iloc[test][features].copy()
                permutation = rng.permutation(len(test))
                x_test.loc[:, present] = x_test[present].to_numpy()[permutation]
                permuted_probability[test] = fold_info["estimator"].predict_proba(
                    x_test
                )[:, 1]
            auc_drops.append(
                baseline_auc - roc_auc_score(y, permuted_probability)
            )
            pr_drops.append(
                baseline_pr_auc - average_precision_score(y, permuted_probability)
            )
        rows.append(
            {
                "block": block,
                "n_columns_permuted": len(present),
                "columns": " | ".join(present),
                "roc_auc_drop_mean": float(np.mean(auc_drops)),
                "roc_auc_drop_sd": (
                    float(np.std(auc_drops, ddof=1)) if repeats > 1 else 0.0
                ),
                "roc_auc_drop_ci_low": float(np.quantile(auc_drops, 0.025)),
                "roc_auc_drop_ci_high": float(np.quantile(auc_drops, 0.975)),
                "pr_auc_drop_mean": float(np.mean(pr_drops)),
                "permutation_repeats": repeats,
            }
        )
    return pd.DataFrame(rows).sort_values(
        "roc_auc_drop_mean", ascending=False, ignore_index=True
    )


def original_step9_check(
    df: pd.DataFrame, l2_probability: np.ndarray, project_root: Path
) -> dict[str, object]:
    """Check whether the all-at-once L2 model reproduces stored step-9 OOF values."""
    path = project_root / "final_report_outputs" / "supplement" / "out_of_fold_predictions.csv"
    if not path.exists():
        return {"stored_step9_predictions_found": False}
    stored = pd.read_csv(path)
    required = {"RID", "full_model_oof_probability"}
    if not required.issubset(stored.columns):
        return {
            "stored_step9_predictions_found": True,
            "stored_step9_columns_valid": False,
        }
    current = pd.DataFrame(
        {"RID": df["RID"].to_numpy(), "kitchen_sink_l2_probability": l2_probability}
    )
    merged = current.merge(stored[list(required)], on="RID", how="inner")
    difference = (
        merged["kitchen_sink_l2_probability"]
        - merged["full_model_oof_probability"]
    ).abs()
    return {
        "stored_step9_predictions_found": True,
        "stored_step9_columns_valid": True,
        "matched_participants": len(merged),
        "max_absolute_probability_difference": float(difference.max()),
        "mean_absolute_probability_difference": float(difference.mean()),
        "exact_or_numerically_equivalent": bool(difference.max() < 1e-10),
    }


def make_figures(
    performance: pd.DataFrame,
    individual_importance: pd.DataFrame,
    model_key: str,
    output_dir: Path,
) -> None:
    colors = ["#2E74B5", "#5B8E7D", "#C17C3B"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(performance))
    yerr = np.vstack(
        [
            performance["roc_auc"] - performance["roc_auc_ci_low"],
            performance["roc_auc_ci_high"] - performance["roc_auc"],
        ]
    )
    ax.bar(x, performance["roc_auc"], color=colors, width=0.62)
    ax.errorbar(x, performance["roc_auc"], yerr=yerr, fmt="none", color="black", capsize=4)
    ax.set_xticks(x, performance["model"], rotation=12, ha="right")
    ax.set_ylabel("Out-of-fold AUROC")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("All-at-once kitchen-sink model comparison")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "kitchen_sink_model_comparison.png", dpi=300)
    plt.close(fig)

    top = individual_importance.head(15).sort_values("roc_auc_drop_mean")
    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    ax.barh(
        [core.pretty_feature(value) for value in top["block"]],
        top["roc_auc_drop_mean"],
        color="#2E74B5",
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean held-out AUROC decrease after permutation")
    ax.set_title(f"Conditional feature importance: {MODEL_LABELS[model_key]}")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "kitchen_sink_feature_importance.png", dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all-at-once ADNI baseline models and permutation importance."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project containing csvs/ and final_report_outputs/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to PROJECT/final_report_outputs/kitchen_sink.",
    )
    parser.add_argument("--bootstrap", type=int, default=3_000)
    parser.add_argument("--permutation-repeats", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else project_root / "final_report_outputs" / "kitchen_sink"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    core.CSV_DIR = project_root / "csvs"

    dx = core.diagnosis_backbone()
    cohort, counts = core.build_cohort(dx, min_stable=24.0)
    df, join_audit = core.build_analysis_data(cohort)
    groups, steps = core.feature_sets(df)
    features = steps["9 + AD biomarkers"]
    y = df["y_convert_2yr"].astype(int).to_numpy()

    predictions: dict[str, np.ndarray] = {}
    fitted_folds: dict[str, list[dict[str, object]]] = {}
    tuning_rows = []
    performance_rows = []
    for model_number, (model_key, (estimator, grid)) in enumerate(
        model_specs().items(), 1
    ):
        probability, folds = fit_nested_oof(
            df, features, model_key, estimator, grid
        )
        predictions[model_key] = probability
        fitted_folds[model_key] = folds
        row = metric_row(
            y,
            probability,
            model_key,
            n_bootstrap=args.bootstrap,
            seed_offset=3_000 + model_number,
        )
        row["n_features"] = len(features)
        performance_rows.append(row)
        for fold in folds:
            tuning_rows.append(
                {
                    "model_key": model_key,
                    "model": MODEL_LABELS[model_key],
                    "outer_fold": fold["fold"],
                    "best_params": json.dumps(fold["best_params"], sort_keys=True),
                    "inner_best_neg_log_loss": fold["inner_best_neg_log_loss"],
                }
            )

    performance = pd.DataFrame(performance_rows)
    comparisons = paired_model_comparisons(y, predictions, args.bootstrap)
    best_model_key = performance.loc[performance["roc_auc"].idxmax(), "model_key"]

    domain_frames = []
    for model_number, model_key in enumerate(MODEL_LABELS, 1):
        domain = permutation_importance(
            df,
            features,
            y,
            predictions[model_key],
            fitted_folds[model_key],
            groups,
            repeats=args.permutation_repeats,
            seed_offset=10_000 + model_number * 100_000,
        )
        domain.insert(0, "model_key", model_key)
        domain.insert(1, "model", MODEL_LABELS[model_key])
        domain_frames.append(domain)
    domain_importance = pd.concat(domain_frames, ignore_index=True)

    individual_blocks = {feature: [feature] for feature in features}
    individual_importance = permutation_importance(
        df,
        features,
        y,
        predictions[best_model_key],
        fitted_folds[best_model_key],
        individual_blocks,
        repeats=args.permutation_repeats,
        seed_offset=1_000_000,
    )
    individual_importance.insert(0, "model_key", best_model_key)
    individual_importance.insert(1, "model", MODEL_LABELS[best_model_key])

    oof = pd.DataFrame(
        {
            "RID": df["RID"],
            "observed_conversion_24m": y,
            **{
                f"{model_key}_oof_probability": probability
                for model_key, probability in predictions.items()
            },
        }
    )
    performance.to_csv(output_dir / "kitchen_sink_model_performance.csv", index=False)
    comparisons.to_csv(output_dir / "kitchen_sink_model_comparisons.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(
        output_dir / "kitchen_sink_tuning_by_fold.csv", index=False
    )
    domain_importance.to_csv(
        output_dir / "kitchen_sink_domain_importance.csv", index=False
    )
    individual_importance.to_csv(
        output_dir / "kitchen_sink_feature_importance.csv", index=False
    )
    oof.to_csv(output_dir / "kitchen_sink_oof_predictions.csv", index=False)
    join_audit.to_csv(output_dir / "kitchen_sink_join_audit.csv", index=False)

    make_figures(performance, individual_importance, best_model_key, output_dir)
    equivalence = original_step9_check(df, predictions["l2_logistic"], project_root)
    manifest = {
        "analysis_name": "all-at-once kitchen-sink sensitivity analysis",
        "random_seed": core.SEED,
        "project_root": str(project_root),
        "cohort": counts,
        "n_features": len(features),
        "features": features,
        "feature_groups": groups,
        "models": MODEL_LABELS,
        "outer_validation": "shared 5-fold stratified out-of-fold cross-validation",
        "inner_validation": "4-fold hyperparameter tuning by negative log loss",
        "bootstrap_resamples": args.bootstrap,
        "permutation_repeats": args.permutation_repeats,
        "importance_model": {
            "model_key": best_model_key,
            "model": MODEL_LABELS[best_model_key],
            "selection_note": (
                "Highest internal OOF AUROC; feature importance is exploratory and "
                "requires external confirmation."
            ),
        },
        "step9_equivalence_check": equivalence,
        "interpretation_constraints": [
            "The L2 all-at-once model is the same specification as original step 9.",
            "Permutation importance is predictive, conditional, and model-specific.",
            "Correlated predictors can divide or mask individual importance.",
            "Internal model comparison does not replace external validation.",
        ],
    }
    (output_dir / "kitchen_sink_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str)
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "cohort_n": len(df),
                "n_features": len(features),
                "best_internal_model": MODEL_LABELS[best_model_key],
                "best_internal_roc_auc": float(performance["roc_auc"].max()),
                "step9_equivalence_check": equivalence,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
