"""Model-specific feature construction for the production GRU."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from services.preparation import SEASON_CATEGORIES, TIME_STEP

DEFAULT_WINDOW = 48
DEFAULT_HORIZON = 1
EXPECTED_FEATURES = 27


def _sequence_values(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    required = {
        "ms", "bloque_tiempo", "temporada", "hora", "pct_posible_cola",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas para preparar la GRU: {sorted(missing)}")

    ordered = frame.sort_values(
        ["bloque_tiempo", "ms"], kind="stable"
    ).reset_index(drop=True).copy()
    season_values = ordered["temporada"].astype("string").str.lower().str.strip()
    unknown = set(season_values.dropna().unique()) - set(SEASON_CATEGORIES)
    if unknown:
        raise ValueError(f"Temporadas no reconocidas para la GRU: {sorted(unknown)}")
    season_dummies = pd.get_dummies(
        pd.Categorical(season_values, categories=SEASON_CATEGORIES),
        prefix="temp",
    ).astype(np.float32)
    season_dummies.index = ordered.index
    ordered = pd.concat(
        [ordered.drop(columns="temporada"), season_dummies], axis=1
    )
    ordered["hora_sin"] = np.sin(2 * np.pi * ordered["hora"] / 24)
    ordered["hora_cos"] = np.cos(2 * np.pi * ordered["hora"] / 24)
    feature_columns = [
        column for column in ordered.columns
        if column not in {"ms", "bloque_tiempo", "__row_id__"}
    ]
    values = ordered[feature_columns].to_numpy(dtype=np.float32)
    if values.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            f"La GRU requiere {EXPECTED_FEATURES} variables; "
            f"la preparación produjo {values.shape[1]}."
        )
    ordered["__prediction_row__"] = np.arange(len(ordered), dtype=np.int64)
    return ordered, values


def _scale_windows(windows: np.ndarray, scaler) -> np.ndarray:
    try:
        imputer = scaler.named_steps["imputer"]
        standard_scaler = scaler.named_steps["scaler"]
    except (AttributeError, KeyError) as exc:
        raise ValueError("El artefacto de escalado GRU no tiene imputer/scaler.") from exc
    if standard_scaler.n_features_in_ != windows.shape[-1]:
        raise ValueError(
            "El scaler GRU no coincide con la cantidad de variables preparadas."
        )
    fill_values = np.nan_to_num(imputer.statistics_, nan=0.0)
    flat = windows.reshape(-1, windows.shape[-1])
    flat = np.where(np.isnan(flat), fill_values, flat)
    return standard_scaler.transform(flat).reshape(windows.shape).astype(np.float32)


def iter_gru_batches(
    frame: pd.DataFrame,
    scaler,
    *,
    window: int = DEFAULT_WINDOW,
    horizon: int = DEFAULT_HORIZON,
    batch_size: int = 512,
) -> Iterator[tuple[object, np.ndarray, np.ndarray]]:
    """Yield (ms, target times, scaled (window, 27) windows) in bounded batches.

    Each window covers `window` continuous 30-minute blocks of one machine and
    predicts the block `horizon` steps after its last block (horizon=48 -> same
    block of the next day). Targets after the last uploaded block are included,
    so the last day of data produces the forecast for the following day.
    """
    if batch_size < 1:
        raise ValueError("batch_size debe ser mayor que cero.")
    if window < 1 or horizon < 1:
        raise ValueError("window y horizon deben ser mayores que cero.")
    ordered, sequence_values = _sequence_values(frame)
    times = pd.to_datetime(ordered["bloque_tiempo"]).to_numpy(
        dtype="datetime64[ns]"
    )
    step = TIME_STEP.to_timedelta64()
    for machine, group in ordered.groupby("ms", sort=False):
        positions = group["__prediction_row__"].to_numpy(dtype=np.int64)
        if len(positions) < window:
            continue
        machine_times = times[positions]
        windows = np.lib.stride_tricks.sliding_window_view(
            sequence_values[positions], window, axis=0
        ).transpose(0, 2, 1)
        ends = np.arange(window - 1, len(positions))

        gaps = np.r_[
            0,
            (np.diff(machine_times) != step).astype(np.int64),
        ]
        gap_prefix = np.cumsum(gaps)
        starts = ends - window + 1
        continuous = (gap_prefix[ends] - gap_prefix[starts]) == 0
        valid_starts = starts[continuous]
        if not len(valid_starts):
            continue
        target_times = machine_times[valid_starts + window - 1] + horizon * step

        for start in range(0, len(valid_starts), batch_size):
            batch = slice(start, start + batch_size)
            yield (
                machine,
                target_times[batch],
                _scale_windows(windows[valid_starts[batch]], scaler),
            )
