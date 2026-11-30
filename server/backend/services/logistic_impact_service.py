"""Explain logistic-regression predictions with the Wald analysis or trained weights."""
from __future__ import annotations

import numpy as np
import pandas as pd

from services.logistic_regression_preparation import (
    LABEL_THRESHOLD,
    build_logistic_features,
    build_logistic_preprocessor,
)
from services.logistic_regression_service import load_model, load_preprocessor


def _model_weight_impact() -> list[dict]:
    """Fallback to the trained logistic model's weights when Wald cannot be fit."""
    model = load_model()
    preprocessor = load_preprocessor()
    weights = model.get_weights()[0].reshape(-1)
    names = list(preprocessor.get_feature_names_out())
    if len(weights) != len(names):
        raise ValueError("No coinciden los pesos del modelo con las variables.")
    rows = [
        {
            "variable": str(name),
            "coefficient": float(coef),
            "wald_z": None,
            "p_value": None,
            "significant": None,
            "source": "model_weights",
        }
        for name, coef in zip(names, weights)
        if np.isfinite(coef)
    ]
    rows.sort(key=lambda r: abs(r["coefficient"]), reverse=True)
    return rows


def analyze_impact(frame: pd.DataFrame) -> list[dict]:
    """Return per-feature impact sorted by greatest absolute value.

    Uses the Wald z-statistic from statsmodels.Logit on the uploaded period when
    possible, and falls back to the trained logistic model's weights if the
    uploaded period cannot support a separate Logit fit.
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        return _model_weight_impact()

    try:
        features, metadata = build_logistic_features(frame)
        if len(features) < 20:
            raise ValueError("Se requieren al menos 20 bloques continuos para analizar el impacto.")

        target = (
            frame.set_index(["ms", "bloque_tiempo"])["pct_posible_cola"]
            .reindex(pd.MultiIndex.from_frame(metadata[["ms", "bloque_tiempo"]]))
            .to_numpy()
            > LABEL_THRESHOLD
        ).astype("int8")
        if target.min() == target.max():
            raise ValueError("El periodo cargado debe incluir bloques con y sin cola para analizar el impacto.")

        transformed = build_logistic_preprocessor(features).fit_transform(features).astype("float64")
        design = sm.add_constant(transformed, has_constant="add")
        days = pd.to_datetime(metadata["bloque_tiempo"]).dt.floor("D").factorize()[0]
        fitted = sm.Logit(target, design).fit(
            disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": days}
        )

        values = pd.DataFrame({
            "variable": design.columns,
            "coefficient": fitted.params.to_numpy(),
            "wald_z": fitted.tvalues.to_numpy(),
            "p_value": fitted.pvalues.to_numpy(),
        })
        values = values[~values["variable"].isin(["const", "Intercept", "(Intercept)"])]
        values["significant"] = values["p_value"] < 0.05
        values = values.reindex(values["wald_z"].abs().sort_values(ascending=False).index)
        rows = [
            {
                "variable": str(row.variable),
                "coefficient": float(row.coefficient),
                "wald_z": float(row.wald_z),
                "p_value": float(row.p_value),
                "significant": bool(row.significant),
                "source": "wald",
            }
            for row in values.itertuples(index=False)
            if np.isfinite(row.wald_z) and np.isfinite(row.p_value)
        ]
        return rows if rows else _model_weight_impact()
    except Exception:
        return _model_weight_impact()
