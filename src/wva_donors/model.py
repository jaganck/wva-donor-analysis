"""Stage 4: train and score the repeat donor models.

Two models predict whether a fresh one off donor gives a second one off gift
within 24 months of their first:

* logistic regression, a simple readable baseline
* XGBoost, the stronger model used for the headline results

Both are judged on a held out test set that neither model saw during
training, so the numbers reflect how the model does on donors it has never
met. Cohen's Kappa is the headline metric because, on a roughly 40/60 split,
raw accuracy rewards a model that just guesses "will not return". The lift
table shows the practical payoff: how much better than random the model is at
finding likely repeat donors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost.sklearn import XGBClassifier

from wva_donors import config as cfg
from wva_donors.features import reduce_categories


@dataclass
class TrainResult:
    """Everything the modelling stage produces.

    Attributes:
        metrics: Json friendly scores, confusion matrix and lift table.
        model: The fitted XGBoost pipeline (preprocessing included).
        X_test: Held out features.
        y_test: Held out target.
        p_test: XGBoost probabilities for the held out donors.
    """

    metrics: dict[str, Any]
    model: Pipeline
    X_test: pd.DataFrame
    y_test: pd.Series
    p_test: np.ndarray


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build the column transformer.

    Numeric columns are median imputed (and scaled for logistic regression).
    Categorical columns are one hot encoded, with levels under 1% folded into
    one infrequent bucket.
    """
    num_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    numeric = Pipeline(num_steps)
    categorical = OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)
    return ColumnTransformer(
        [
            ("num", numeric, cfg.NUMERIC_FEATURES),
            ("cat", categorical, cfg.CATEGORICAL_FEATURES),
        ]
    )


def classification_metrics(
    y_true: ArrayLike, y_pred: ArrayLike, y_prob: ArrayLike
) -> dict[str, float]:
    """Score one model: Kappa, accuracy, precision, recall, F1 and AUC (3 dp)."""
    return {
        "kappa": round(float(cohen_kappa_score(y_true, y_pred)), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
        "auc": round(float(roc_auc_score(y_true, y_prob)), 3),
    }


def lift_table(
    y_true: ArrayLike, y_prob: ArrayLike, n_bins: int = 10
) -> tuple[pd.DataFrame, float]:
    """Rank donors by predicted probability, split into equal groups, and score each.

    The top group is who WVA would call first, so its actual repeat rate is
    the real world payoff of the model.

    Args:
        y_true: Actual outcomes (1 = gave again).
        y_prob: Predicted probability of giving again.
        n_bins: Number of equal sized groups (10 gives deciles).

    Returns:
        The table (``decile``, ``donors``, ``actual_repeat_rate``,
        ``lift_vs_baseline``) and the baseline repeat rate.
    """
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob)})
    df = df.sort_values("p", ascending=False).reset_index(drop=True)
    df["decile"] = (np.arange(len(df)) // (len(df) / n_bins)).astype(int) + 1
    baseline = float(df["y"].mean())
    tbl = (
        df.groupby("decile")
        .agg(donors=("y", "size"), actual_repeat_rate=("y", "mean"))
        .reset_index()
    )
    tbl["lift_vs_baseline"] = (tbl["actual_repeat_rate"] / baseline).round(2)
    tbl["actual_repeat_rate"] = tbl["actual_repeat_rate"].round(3)
    return tbl, round(baseline, 3)


def plot_lift(lift: pd.DataFrame | list[dict[str, Any]], baseline: float, path: Path) -> Path:
    """Draw the actual repeat rate of each decile against the baseline and save it.

    Works from either a lift table or the ``lift_table`` records stored in
    ``metrics.json``, so the README chart can be redrawn from committed
    results without the raw data.
    """
    tbl = pd.DataFrame(lift)
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    colours = [cfg.WV_ORANGE if r >= baseline else cfg.WV_GREY for r in tbl["actual_repeat_rate"]]
    x = np.arange(len(tbl))
    ax.bar(x, tbl["actual_repeat_rate"], color=colours)
    ax.set_xticks(x, [str(d) for d in tbl["decile"]])
    ax.axhline(baseline, color=cfg.WV_GREY, linestyle="--", label=f"base rate {baseline:.0%}")
    for xi, rate in zip(x, tbl["actual_repeat_rate"], strict=True):
        ax.text(float(xi), rate + 0.01, f"{rate:.0%}", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Decile of predicted probability (1 = ranked most likely to return)")
    ax.set_ylabel("Actual share who gave again within 24 months")
    ax.set_title("XGBoost lift on held out donors", color=cfg.WV_GREY)
    ax.set_ylim(0, max(1.0, float(tbl["actual_repeat_rate"].max()) + 0.08))
    ax.legend(loc="upper right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg.FIG_DPI)
    return path


def calibrate(model: Pipeline, X_tr: pd.DataFrame, y_tr: pd.Series) -> CalibratedClassifierCV:
    """Wrap a fitted model so its probabilities mean what they say.

    Raw XGBoost scores are good at ranking but not at being true probabilities:
    a score of 0.8 does not reliably mean an 80% chance. For a fundraising team
    deciding who to call, a calibrated probability is directly usable, so we fit
    an isotonic calibration on the training data with cross validation.
    """
    calibrated = CalibratedClassifierCV(model, method="isotonic", cv=3)
    calibrated.fit(X_tr, y_tr)
    return calibrated


def plot_reliability(y_true: ArrayLike, p_raw: ArrayLike, p_cal: ArrayLike, path: Path) -> Path:
    """Draw a reliability curve for the raw and calibrated probabilities.

    A perfectly calibrated model sits on the diagonal: among donors it scored at
    0.7, about 70% should actually give again. The closer to the diagonal, the
    more trustworthy the number.
    """
    fig = Figure(figsize=(7, 7))
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], linestyle="--", color=cfg.WV_GREY, label="perfect")
    for probs, label, colour in (
        (p_raw, "XGBoost (raw)", cfg.WV_GOLD),
        (p_cal, "XGBoost (calibrated)", cfg.WV_ORANGE),
    ):
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", color=colour, label=label)
    ax.set_xlabel("Predicted probability of a repeat gift")
    ax.set_ylabel("Actual share who gave again")
    ax.set_title("Probability calibration", color=cfg.WV_GREY)
    ax.legend(loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg.FIG_DPI)
    return path


def split_data(
    feat: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Prepare features and make the stratified train/test split."""
    feat = reduce_categories(feat, cfg.CATEGORICAL_FEATURES, cfg.TOP_N_CATEGORIES)
    X = feat[cfg.NUMERIC_FEATURES + cfg.CATEGORICAL_FEATURES]
    y = feat[cfg.TARGET].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg.TEST_SIZE, stratify=y, random_state=cfg.RANDOM_STATE
    )
    return X_tr, X_te, y_tr, y_te


def train(feat: pd.DataFrame, fig_dir: Path | None = None) -> TrainResult:
    """Train both models on the modelling frame and score them on held out donors.

    Args:
        feat: The modelling frame from :func:`wva_donors.features.build_modelling_frame`.
        fig_dir: When given, the lift chart is saved there as ``lift_by_decile.png``.

    Returns:
        A :class:`TrainResult` with the metrics and the fitted XGBoost model.
    """
    X_tr, X_te, y_tr, y_te = split_data(feat)
    threshold = cfg.DECISION_THRESHOLD

    results: dict[str, Any] = {
        "target_positive_rate": round(float(pd.concat([y_tr, y_te]).mean()), 4),
        "n_train": len(X_tr),
        "n_test": len(X_te),
    }

    # ----- Logistic regression (readable baseline) --------------------------
    logit = Pipeline(
        [
            ("prep", make_preprocessor(scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=1000, random_state=cfg.RANDOM_STATE)),
        ]
    )
    logit.fit(X_tr, y_tr)
    p_lo = logit.predict_proba(X_te)[:, 1]
    results["logistic"] = classification_metrics(y_te, (p_lo >= threshold).astype(int), p_lo)

    # ----- XGBoost (headline model) -----------------------------------------
    xgb = Pipeline(
        [
            ("prep", make_preprocessor(scale_numeric=False)),
            ("clf", XGBClassifier(**cfg.XGB_PARAMS)),
        ]
    )
    xgb.fit(X_tr, y_tr)
    p_xg = xgb.predict_proba(X_te)[:, 1]
    pred_xg = (p_xg >= threshold).astype(int)
    results["xgboost"] = classification_metrics(y_te, pred_xg, p_xg)
    results["xgboost_confusion"] = confusion_matrix(y_te, pred_xg, labels=[0, 1]).tolist()

    # ----- LightGBM (second strong model, for comparison) -------------------
    lgbm = Pipeline(
        [
            ("prep", make_preprocessor(scale_numeric=False)),
            ("clf", LGBMClassifier(**cfg.LGBM_PARAMS)),
        ]
    )
    lgbm.fit(X_tr, y_tr)
    p_lg = lgbm.predict_proba(X_te)[:, 1]
    results["lightgbm"] = classification_metrics(y_te, (p_lg >= threshold).astype(int), p_lg)

    # ----- Calibration: make the probabilities trustworthy ------------------
    calibrated = calibrate(xgb, X_tr, y_tr)
    p_cal = calibrated.predict_proba(X_te)[:, 1]
    results["calibration"] = {
        "brier_raw": round(float(brier_score_loss(y_te, p_xg)), 4),
        "brier_calibrated": round(float(brier_score_loss(y_te, p_cal)), 4),
    }
    if fig_dir is not None:
        plot_reliability(y_te, p_xg, p_cal, fig_dir / "calibration.png")

    lift, baseline = lift_table(y_te, p_xg)
    results["baseline_repeat_rate"] = baseline
    results["lift_top_decile"] = float(lift.loc[0, "actual_repeat_rate"])
    results["lift_table"] = lift.to_dict(orient="records")

    if fig_dir is not None:
        plot_lift(lift, baseline, fig_dir / "lift_by_decile.png")

    return TrainResult(metrics=results, model=xgb, X_test=X_te, y_test=y_te, p_test=p_xg)
