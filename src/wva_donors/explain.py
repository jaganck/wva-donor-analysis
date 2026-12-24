"""Stage 4b: explain the XGBoost model with SHAP.

The lift table shows that the model works. SHAP shows *why*: it splits each
prediction into the contribution of every feature, so the fundraising team can
see what pushes a donor toward giving again and by how much. Model agnostic
explanations like this are now the standard way to turn a tree model's output
into something a non technical team can act on.

Two outputs:

* a global summary (which features matter most across all donors)
* a short table of the most influential features with their direction

Everything runs on the held out test donors, using the already fitted model
from :func:`wva_donors.model.train`, so nothing is retrained here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure
from sklearn.pipeline import Pipeline

from wva_donors import config as cfg


def _feature_names(model: Pipeline) -> list[str]:
    """Pull the post preprocessing feature names out of the fitted pipeline.

    XGBoost rejects the characters ``[``, ``]`` and ``<`` in feature names (the
    gift size bands use ``<=20``), so those are swapped for readable words.
    """
    prep = model.named_steps["prep"]
    raw = prep.get_feature_names_out()
    clean = []
    for name in raw:
        name = str(name).replace("<=", "le_").replace("<", "lt_")
        name = name.replace("[", "(").replace("]", ")")
        clean.append(name)
    return clean


def shap_values_for(model: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute SHAP values for the test donors.

    The pipeline preprocesses the raw feature frame first, then the tree
    explainer runs on the transformed matrix. Returns the SHAP value array and
    the transformed feature frame (same columns) so the two line up.
    """
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    X_trans = prep.transform(X)
    # The one hot encoder can return a sparse matrix; densify it so SHAP and
    # pandas both get a plain 2-d array.
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    X_trans = np.asarray(X_trans)
    names = _feature_names(model)
    X_trans_df = pd.DataFrame(X_trans, columns=names, index=X.index)

    explainer = shap.TreeExplainer(clf)
    values = explainer.shap_values(X_trans_df)
    return np.asarray(values), X_trans_df


def top_features(values: np.ndarray, X_trans: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    """Rank features by mean absolute SHAP value (overall importance).

    Also reports the sign of the correlation between the feature value and its
    SHAP value, which says whether a higher value pushes the prediction up or
    down. Positive means a higher value makes a repeat gift more likely.
    """
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:n]
    rows = []
    for i in order:
        col = X_trans.columns[i]
        fv = X_trans.iloc[:, i].to_numpy()
        sv = values[:, i]
        # Direction: do higher feature values go with higher SHAP values?
        if np.std(fv) > 0 and np.std(sv) > 0:
            direction = "up" if np.corrcoef(fv, sv)[0, 1] > 0 else "down"
        else:
            direction = "flat"
        rows.append(
            {
                "feature": col,
                "mean_abs_shap": round(float(mean_abs[i]), 4),
                "direction": direction,
            }
        )
    return pd.DataFrame(rows)


def plot_summary(values: np.ndarray, X_trans: pd.DataFrame, path: Path) -> Path:
    """Save a SHAP bar summary of the most important features."""
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:12]
    names = [X_trans.columns[i] for i in order][::-1]
    vals = [mean_abs[i] for i in order][::-1]

    fig = Figure(figsize=(8, 6))
    ax = fig.subplots()
    ax.barh(names, vals, color=cfg.WV_ORANGE)
    ax.set_xlabel("Mean absolute SHAP value (impact on prediction)")
    ax.set_title("What drives a repeat gift, by SHAP", color=cfg.WV_GREY)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg.FIG_DPI)
    return path


def run(model: Pipeline, X_test: pd.DataFrame, fig_dir: Path | None = None) -> dict[str, Any]:
    """Explain the fitted model and optionally save the summary figure.

    Args:
        model: The fitted XGBoost pipeline from :func:`wva_donors.model.train`.
        X_test: The held out feature frame.
        fig_dir: When given, saves ``shap_summary.png`` there.

    Returns:
        A dict with the ranked top features (json friendly).
    """
    values, X_trans = shap_values_for(model, X_test)
    top = top_features(values, X_trans)
    if fig_dir is not None:
        plot_summary(values, X_trans, fig_dir / "shap_summary.png")
    return {"top_features": top.to_dict(orient="records")}
