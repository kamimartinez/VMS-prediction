"""Utilidades para evaluar los modelos guardados sobre el test cronológico.

Uso en los notebooks:

    from setup import load_test_data, prepare_models

    data = load_test_data()
    models, predictions = prepare_models(data)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "pct_posible_cola"
LABEL_THRESHOLD = 0.5
SEASON_CATEGORIES = ["invierno", "primavera", "verano", "otoño"]
MACHINE_CATEGORIES = ["VMS 1", "VMS 2", "VMS 3"]

MODEL_FILES = {
    "Regresión logística": Path("logistic-regression") / "logistic_regresion.keras",
    "LSTM": Path("lstm") / "lstm_model.keras",
    "GRU": Path("gru") / "gru_E2_w48.keras",
    "TCN": Path("tcn") / "tcn_classification_base_w48.keras",
}
MLP_MODEL_FILE = Path("mlp") / "mlp_classifier.joblib"
GRU_SCALER_FILE = Path("gru") / "gru_E2_w48_scaler.joblib"
GRU_CONFIG_FILE = Path("gru") / "gru_E2_w48_config.json"
LSTM_PREPROCESSOR_FILE = Path("lstm") / "preprocessor.joblib"
LSTM_CONFIG_FILE = Path("lstm") / "lstm_config.json"
LOGISTIC_THRESHOLD_FILE = (
    Path("logistic-regression") / "logistic_regresion_threshold.json"
)


def _set_single_machine_categories(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep one-hot model inputs consistent when inference uses one machine."""
    frame = frame.copy()
    categories_by_column = {
        "ms": sorted(MACHINE_CATEGORIES),
        "temporada": sorted(SEASON_CATEGORIES),
    }
    for column, categories in categories_by_column.items():
        values = frame[column].astype(str)
        unknown = set(values.unique()) - set(categories)
        if unknown:
            raise ValueError(
                f"Categorías no reconocidas en {column}: {sorted(unknown)}"
            )
        frame[column] = pd.Categorical(values, categories=categories)
    return frame


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
@dataclass
class TestData:
    """Contenedor con todo lo necesario para evaluar los modelos."""

    project_root: Path
    models_path: Path
    metadata: dict
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    full_data: pd.DataFrame  # train + validación + test, con columna __row_id__
    train_end: int
    validation_end: int
    test_rows: np.ndarray
    gru_decision_threshold: float
    gru_window: int
    gru_horizon: int
    logistic_decision_threshold: float
    lstm_decision_threshold: float
    lstm_window: int
    lstm_horizon: int
    lstm_validation_cutoff: pd.Timestamp
    target: str = TARGET
    label_threshold: float = LABEL_THRESHOLD

    def actual_labels(self, rows) -> np.ndarray:
        """Etiqueta real (hay_cola) para las filas indicadas."""
        values = self.full_data.loc[rows, self.target].to_numpy()
        return (values > self.label_threshold).astype(np.int32)


def _find_project_root() -> Path:
    root = next(
        (
            path
            for path in Path(__file__).resolve().parents
            if (path / "models").is_dir()
            and (path / "data").is_dir()
            and (path / "notebooks" / "evaluation" / "setup.py").is_file()
        ),
        None,
    )
    if root is None:
        raise FileNotFoundError(
            "No se encontró la raíz del proyecto desde notebooks/evaluation/setup.py."
        )
    return root


def _load_logistic_decision_threshold(models_path: Path) -> float:
    path = models_path / LOGISTIC_THRESHOLD_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el umbral de decisión logística: {path}. "
            "Ejecuta la celda de umbral del notebook LogisticRegression.ipynb."
        )

    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Configuración de umbral inválida: {path}") from exc

    if not isinstance(config, dict):
        raise ValueError(f"La configuración de umbral debe ser un objeto JSON: {path}")
    threshold = config.get("decision_threshold")
    label_threshold = config.get("label_threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError(f"Umbral de decisión logística inválido en {path}.")
    if (
        isinstance(label_threshold, bool)
        or not isinstance(label_threshold, (int, float))
        or not np.isfinite(label_threshold)
        or label_threshold != LABEL_THRESHOLD
    ):
        raise ValueError(
            f"La definición de cola en {path} debe ser {LABEL_THRESHOLD}."
        )
    return float(threshold)


def _load_gru_config(models_path: Path) -> dict:
    path = models_path / GRU_CONFIG_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró la configuración de umbral GRU: {path}. "
            "Ejecuta la celda de exportación del notebook GRU."
        )

    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Configuración de umbral GRU inválida: {path}") from exc

    if not isinstance(config, dict):
        raise ValueError(f"La configuración GRU debe ser un objeto JSON: {path}")
    threshold = config.get("threshold_decision")
    label_threshold = config.get("threshold_label")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError(f"Umbral de decisión GRU inválido en {path}.")
    if (
        isinstance(label_threshold, bool)
        or not isinstance(label_threshold, (int, float))
        or not np.isfinite(label_threshold)
        or label_threshold != LABEL_THRESHOLD
    ):
        raise ValueError(
            f"La definición de cola en {path} debe ser {LABEL_THRESHOLD}."
        )
    window = config.get("window")
    horizon = config.get("horizon", 1)   # los modelos viejos (sin horizon) predicen el bloque siguiente
    if (
        isinstance(window, bool)
        or not isinstance(window, int)
        or window < 1
        or isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or horizon < 1
    ):
        raise ValueError(f"Ventana u horizonte GRU inválido en {path}.")
    return {"decision_threshold": float(threshold), "window": window, "horizon": horizon}


def _load_lstm_config(models_path: Path) -> dict:
    path = models_path / LSTM_CONFIG_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró la configuración LSTM: {path}. "
            "Ejecuta la celda de exportación en lstm_2.ipynb."
        )

    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Configuración LSTM inválida: {path}") from exc

    if not isinstance(config, dict):
        raise ValueError(f"La configuración LSTM debe ser un objeto JSON: {path}")

    threshold = config.get("decision_threshold")
    label_threshold = config.get("label_threshold")
    window = config.get("window")
    horizon = config.get("horizon")
    cutoff = config.get("validation_cutoff")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError(f"Umbral de decisión LSTM inválido en {path}.")
    if (
        isinstance(label_threshold, bool)
        or not isinstance(label_threshold, (int, float))
        or label_threshold != LABEL_THRESHOLD
    ):
        raise ValueError(
            f"La definición de cola en {path} debe ser {LABEL_THRESHOLD}."
        )
    if config.get("objective") != "punto":
        raise ValueError(
            f"La evaluación LSTM requiere objective='punto' en {path}."
        )
    if (
        isinstance(window, bool)
        or not isinstance(window, int)
        or window < 1
        or isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or horizon < 1
    ):
        raise ValueError(f"Ventana u horizonte LSTM inválido en {path}.")
    try:
        validation_cutoff = pd.Timestamp(cutoff)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Fecha validation_cutoff LSTM inválida en {path}.") from exc
    if pd.isna(validation_cutoff):
        raise ValueError(f"Fecha validation_cutoff LSTM inválida en {path}.")

    return {
        "decision_threshold": float(threshold),
        "window": window,
        "horizon": horizon,
        "validation_cutoff": validation_cutoff,
    }


def load_test_data(project_root=None, verbose: bool = True) -> TestData:
    """Carga data/test_data.npz y reconstruye las particiones train/val/test."""
    project_root = Path(project_root) if project_root else _find_project_root()
    split_path = project_root / "data" / "test_data.npz"
    models_path = project_root / "models"
    gru_config = _load_gru_config(models_path)
    logistic_decision_threshold = _load_logistic_decision_threshold(models_path)
    lstm_config = _load_lstm_config(models_path)

    if not split_path.exists():
        raise FileNotFoundError(
            f"No existe {split_path}. "
            "Ejecuta notebooks/modeling/create_test_split.py primero."
        )

    with np.load(split_path, allow_pickle=False) as archive:
        columns = archive["columns"].tolist()
        metadata = json.loads(archive["metadata_json"].item())
        partitions = {
            name: pd.DataFrame({
                column: archive[f"{name}__{column}"] for column in columns
            })
            for name in ("train", "validation", "test")
        }

    train, validation, test = (
        partitions["train"], partitions["validation"], partitions["test"]
    )
    full_data = pd.concat([train, validation, test], ignore_index=True)
    full_data["bloque_tiempo"] = pd.to_datetime(full_data["bloque_tiempo"])
    full_data["__row_id__"] = np.arange(len(full_data), dtype=np.int64)

    train_end = len(train)
    validation_end = train_end + len(validation)
    test_rows = np.arange(validation_end, len(full_data), dtype=np.int64)

    assert len(test) == metadata["rows"]["test"]
    assert len(test_rows) == len(test)
    assert TARGET in full_data.columns

    data = TestData(
        project_root=project_root,
        models_path=models_path,
        metadata=metadata,
        train=train,
        validation=validation,
        test=test,
        full_data=full_data,
        train_end=train_end,
        validation_end=validation_end,
        test_rows=test_rows,
        gru_decision_threshold=gru_config["decision_threshold"],
        gru_window=gru_config["window"],
        gru_horizon=gru_config["horizon"],
        logistic_decision_threshold=logistic_decision_threshold,
        lstm_decision_threshold=lstm_config["decision_threshold"],
        lstm_window=lstm_config["window"],
        lstm_horizon=lstm_config["horizon"],
        lstm_validation_cutoff=lstm_config["validation_cutoff"],
    )

    if verbose:
        print(f"Datos: {len(full_data):,} filas; train={len(train):,}, "
              f"validación={len(validation):,}, test={len(test):,}")
        print(f"Test cronológico: {test['bloque_tiempo'].min()} -> "
              f"{test['bloque_tiempo'].max()}")
        available_models = sorted(
            p.relative_to(models_path).as_posix()
            for pattern in ("*.keras", "*.joblib")
            for p in models_path.rglob(pattern)
        )
        print("Modelos disponibles:", available_models)
    return data


# --------------------------------------------------------------------------
# Modelos
# --------------------------------------------------------------------------
def _load_model(models_path: Path, filename: str):
    path = models_path / filename
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el modelo requerido: {path}")
    return tf.keras.models.load_model(path, compile=False)


def _check_input_shape(model, expected_shape, model_name):
    actual_shape = tuple(model.input_shape[1:])
    if actual_shape != tuple(expected_shape):
        raise ValueError(
            f"{model_name}: forma de entrada esperada {actual_shape}, "
            f"pero la preparación produjo {tuple(expected_shape)}."
        )


def _predict_scores(model, features):
    return model.predict(features, batch_size=256, verbose=0).reshape(-1)


# ----- GRU y TCN (cada uno con su propia ventana y horizonte) ----------------------------------------------------------
def _build_sequence_values(data: TestData):
    full_data = data.full_data
    frame = full_data.copy()
    season_values = frame["temporada"].astype("string").str.lower().str.strip()
    unknown = set(season_values.dropna().unique()) - set(SEASON_CATEGORIES)
    if unknown:
        raise ValueError(f"Temporadas no reconocidas: {sorted(unknown)}")

    season_dummies = pd.get_dummies(
        pd.Categorical(season_values, categories=SEASON_CATEGORIES),
        prefix="temp",
    ).astype(np.float32)
    season_dummies.index = frame.index
    frame = pd.concat([frame.drop(columns="temporada"), season_dummies], axis=1)
    frame["hora_sin"] = np.sin(2 * np.pi * frame["hora"] / 24)
    frame["hora_cos"] = np.cos(2 * np.pi * frame["hora"] / 24)

    columns = [
        c for c in frame.columns if c not in {"ms", "bloque_tiempo", "__row_id__"}
    ]
    return columns, frame[columns].to_numpy(dtype=np.float32)


def _make_gru_scaler(models_path: Path, n_features: int):
    """Aplica la imputación a mano y usa el StandardScaler guardado.

    Evita el error de _fill_dtype por diferencias de versión de scikit-learn.
    """
    pipeline = joblib.load(models_path / GRU_SCALER_FILE)
    imputer = pipeline.named_steps["imputer"]
    std = pipeline.named_steps["scaler"]
    if std.n_features_in_ != n_features:
        raise ValueError("El scaler GRU no coincide con las variables secuenciales.")
    fill = np.nan_to_num(imputer.statistics_, nan=0.0)

    def scale(windows):
        flat = windows.reshape(-1, n_features)
        flat = np.where(np.isnan(flat), fill, flat)
        return std.transform(flat).reshape(windows.shape).astype(np.float32)

    return scale


def _make_tcn_scaler(sequence_values, train_end: int, n_features: int):
    """El TCN no guarda scaler: se ajusta solo con train."""
    scaler = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ]).fit(sequence_values[:train_end])

    def scale(windows):
        flat = windows.reshape(-1, n_features)
        return scaler.transform(flat).reshape(windows.shape).astype(np.float32)

    return scale


def _predict_sequence(data: TestData, model, scale, sequence_values,
                      window: int, horizon: int, name: str) -> pd.Series:
    """Predice cada bloque de test t con la ventana [t-horizon-window+1, t-horizon].

    horizon=1  -> la ventana termina en el bloque anterior (siguiente bloque).
    horizon=48 -> la ventana termina 24 h antes (mismo bloque del día siguiente).
    Solo se usan ventanas sin huecos de tiempo entre su inicio y el objetivo,
    igual que en el entrenamiento.
    """
    ordered = data.full_data.sort_values(["ms", "bloque_tiempo"], kind="stable")
    step = np.timedelta64(30, "m")
    offset = window - 1 + horizon
    score_parts, id_parts = [], []

    for _, robot_rows in ordered.groupby("ms", sort=False):
        row_ids = robot_rows["__row_id__"].to_numpy(dtype=np.int64)
        times = robot_rows["bloque_tiempo"].to_numpy(dtype="datetime64[ns]")
        if len(row_ids) <= offset:
            continue

        targets = np.arange(offset, len(row_ids))
        starts = targets - offset
        gaps = np.r_[0, (np.diff(times) != step).astype(np.int64)]
        gap_prefix = np.cumsum(gaps)
        selected = (
            (gap_prefix[targets] - gap_prefix[starts] == 0)
            & (row_ids[targets] >= data.validation_end)
        )
        if not selected.any():
            continue

        windows = np.lib.stride_tricks.sliding_window_view(
            sequence_values[row_ids], window, axis=0
        ).transpose(0, 2, 1)
        scaled = scale(windows[starts[selected]])
        score_parts.append(_predict_scores(model, scaled))
        id_parts.append(row_ids[targets[selected]])
        del scaled

    if not id_parts:
        raise ValueError(f"No se generaron ventanas de test para {name}.")

    all_ids = np.concatenate(id_parts)
    order = np.argsort(all_ids)
    return pd.Series(np.concatenate(score_parts)[order], index=all_ids[order])


def _predict_gru(data: TestData, model, sequence_columns, sequence_values):
    """GRU: ventana y horizonte salen de su config (gru_E2_w48_config.json)."""
    n_features = len(sequence_columns)
    shape = (data.gru_window, n_features)
    _check_input_shape(model, shape, "GRU")
    scale = _make_gru_scaler(data.models_path, n_features)
    scores = _predict_sequence(
        data, model, scale, sequence_values,
        data.gru_window, data.gru_horizon, "GRU",
    )
    return scores, shape


def _predict_tcn(data: TestData, model, sequence_columns, sequence_values):
    """TCN: predice el siguiente bloque (horizonte 1) con la ventana de su modelo."""
    n_features = len(sequence_columns)
    window = int(model.input_shape[1])
    shape = (window, n_features)
    _check_input_shape(model, shape, "TCN")
    scale = _make_tcn_scaler(sequence_values, data.train_end, n_features)
    scores = _predict_sequence(
        data, model, scale, sequence_values, window, 1, "TCN",
    )
    return scores, shape


# ----- LSTM ---------------------------------------------------------------
def _predict_lstm(data: TestData, model, machine_isolated: bool = False):
    frame = data.full_data.drop(columns="__row_id__").copy()
    frame["ms"] = frame["ms"].astype(str)
    frame["temporada"] = frame["temporada"].astype(str)
    if machine_isolated:
        frame = _set_single_machine_categories(frame)
    frame = pd.get_dummies(frame, columns=["ms", "temporada"], dtype="float32")
    frame["cola"] = (frame[data.target] > data.label_threshold).astype(np.float32)
    # The evaluation split contains only observed, continuous half-hour rows.
    frame["observado"] = np.float32(1.0)
    features = frame.drop(columns="bloque_tiempo")
    preprocessor_path = data.models_path / LSTM_PREPROCESSOR_FILE
    if not preprocessor_path.exists():
        raise FileNotFoundError(
            f"No se encontró el preprocesador LSTM requerido: {preprocessor_path}"
        )
    preprocessor = joblib.load(preprocessor_path)
    expected_columns = list(preprocessor.feature_names_in_)
    missing_columns = set(expected_columns) - set(features.columns)
    extra_columns = set(features.columns) - set(expected_columns)
    if missing_columns or extra_columns:
        raise ValueError(
            "Las variables de evaluación LSTM no coinciden con el preprocesador: "
            f"faltan={sorted(missing_columns)}, sobran={sorted(extra_columns)}."
        )
    matrix = np.asarray(
        preprocessor.transform(features.loc[:, expected_columns]),
        dtype=np.float32,
    )

    window = data.lstm_window
    horizon = data.lstm_horizon
    _check_input_shape(model, (window, matrix.shape[1]), "LSTM")
    offset = window - 1 + horizon
    step = np.timedelta64(30, "m")
    cutoff = np.datetime64(data.lstm_validation_cutoff)
    score_parts = []
    target_parts = []

    for _, machine_rows in data.full_data.groupby("ms", sort=False):
        machine_rows = machine_rows.sort_values("bloque_tiempo", kind="stable")
        row_ids = machine_rows["__row_id__"].to_numpy(dtype=np.int64)
        timestamps = machine_rows["bloque_tiempo"].to_numpy(
            dtype="datetime64[ns]"
        )
        if len(row_ids) <= offset:
            continue

        target_positions = np.arange(offset, len(row_ids))
        starts = target_positions - offset
        gaps = np.r_[0, (np.diff(timestamps) != step).astype(np.int64)]
        gap_prefix = np.cumsum(gaps)
        selected = (
            (gap_prefix[target_positions] - gap_prefix[starts] == 0)
            & (timestamps[target_positions] >= cutoff)
        )
        target_positions = target_positions[selected]
        if target_positions.size == 0:
            continue

        window_starts = target_positions - horizon - window + 1
        window_ids = row_ids[
            window_starts[:, None] + np.arange(window)
        ]
        score_parts.append(
            _predict_scores(model, matrix[window_ids])
        )
        target_parts.append(row_ids[target_positions])

    if not target_parts:
        raise ValueError("No se generaron ventanas de test para LSTM.")

    target_ids = np.concatenate(target_parts)
    scores = np.concatenate(score_parts)
    order = np.argsort(target_ids)
    return (
        pd.Series(scores[order], index=target_ids[order]),
        (window, matrix.shape[1]),
    )


# ----- Regresión logística --------------------------------------------------
def _predict_logistic(data: TestData, model, machine_isolated: bool = False):
    target = data.target
    frame = data.full_data.sort_values(
        ["ms", "bloque_tiempo"], kind="stable"
    ).reset_index(drop=True)
    groups = frame.groupby("ms", sort=False)
    continuous_rows = (
        frame["bloque_tiempo"] - groups["bloque_tiempo"].shift(1)
    ) == pd.Timedelta("30min")

    lag_columns = [
        c for c in ["total_ordenios", "duracion_total_min",
                    "pct_ocupacion_robot", "hubo_ordenios"]
        if c in frame.columns
    ]
    for column in lag_columns:
        frame[f"{column}_anterior"] = groups[column].shift(1).where(continuous_rows)
    frame["pct_cola_anterior"] = groups[target].shift(1).where(continuous_rows)
    frame["hora_sin"] = np.sin(2 * np.pi * frame["hora"] / 24)
    frame["hora_cos"] = np.cos(2 * np.pi * frame["hora"] / 24)
    frame["dia_sin"] = np.sin(2 * np.pi * frame["dia_semana"] / 7)
    frame["dia_cos"] = np.cos(2 * np.pi * frame["dia_semana"] / 7)
    frame["cola"] = (frame[target] > data.label_threshold).astype(np.float32)

    frame = frame.sort_values(["bloque_tiempo", "ms"], kind="stable").reset_index(drop=True)
    clean = (
        frame.drop(columns=lag_columns)
        .dropna(subset=["pct_cola_anterior"])
        .copy()
        .reset_index(drop=True)
    )
    clean["ms"] = clean["ms"].astype(str)
    clean["temporada"] = clean["temporada"].astype(str)
    if machine_isolated:
        clean = _set_single_machine_categories(clean)
    clean = pd.get_dummies(
        clean, columns=["ms", "temporada"], dtype="float32", drop_first=True
    )

    drop_columns = [
        target, "bloque_tiempo", "cola", "produccion_promedio", "sin_etapa",
        "hora", "dia_semana", "vacas_activas_dia", "__row_id__",
    ]
    row_ids = clean["__row_id__"].to_numpy(dtype=np.int64)
    features = clean.drop(columns=drop_columns)

    dummies = [c for c in features.columns if c.startswith(("ms_", "temporada_"))]
    categoricals = features.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    numerics = [
        c for c in features.select_dtypes(include="number").columns
        if c not in dummies and c != "cola"
    ]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
                ("scaler", StandardScaler()),
            ]), numerics),
            ("bin", "passthrough", dummies),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             categoricals),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    train_count = int(len(features) * 0.70)
    preprocessor.fit(features.iloc[:train_count])
    matrix = preprocessor.transform(features).astype(np.float32)

    _check_input_shape(model, (matrix.shape[1],), "Regresión logística")
    is_test = row_ids >= data.validation_end
    scores = _predict_scores(model, matrix[is_test])
    return pd.Series(scores, index=row_ids[is_test]), matrix.shape[1]


# ----- MLP ----------------------------------------------------------------
def _prepare_mlp_features(data: TestData, machine_isolated: bool = False):
    """Reproduce la ingeniería de variables del notebook de entrenamiento MLP."""
    frame = data.full_data.copy()
    frame["produccion_promedio"] = frame["produccion_promedio"].fillna(0)
    frame["hay_cola"] = (
        frame[data.target] > data.label_threshold
    ).astype(np.int32)

    frame = frame.sort_values(["ms", "bloque_tiempo"]).reset_index(drop=True)
    groups = frame.groupby("ms")
    continuous_rows = (
        frame["bloque_tiempo"] - groups["bloque_tiempo"].shift(1)
    ) == pd.Timedelta("30min")
    lag_columns = [
        "total_ordenios", "produccion_promedio", "duracion_total_min",
        "patadas_totales", "desviaciones_leche_totales", "ordenios_con_lavado",
        "pct_primer_parto", "pct_fresca", "pct_alta", "pct_baja",
        "pct_extendida", "hubo_ordenios", "pct_ocupacion_robot", "hubo_lavado",
        "ordenios_otros_robots", "sin_etapa", "vacas_activas_dia",
    ]
    lag_columns = [column for column in lag_columns if column in frame.columns]
    for column in lag_columns:
        frame[f"{column}_anterior"] = groups[column].shift(1).where(continuous_rows)
    frame["pct_cola_anterior"] = (
        groups[data.target].shift(1).where(continuous_rows)
    )
    frame = frame.drop(columns=lag_columns)

    frame = frame.sort_values(["ms", "bloque_tiempo"]).reset_index(drop=True)
    groups = frame.groupby("ms")

    def lag(column, periods):
        contiguous = (
            frame["bloque_tiempo"] - groups["bloque_tiempo"].shift(periods)
        ) == pd.Timedelta(minutes=30 * periods)
        return groups[column].shift(periods).where(contiguous)

    def moving_average(column, window):
        return frame.groupby("ms")[column].transform(
            lambda values: values.rolling(window, min_periods=1).mean()
        )

    for periods in (2, 3, 4):
        frame[f"pct_cola_t-{periods}"] = lag(data.target, periods)
    frame["pct_cola_ayer_misma_hora"] = lag(data.target, 48)
    frame["pct_cola_semana_pasada"] = lag(data.target, 336)
    frame["pct_cola_media_2h"] = moving_average("pct_cola_anterior", 4)
    frame["pct_cola_media_6h"] = moving_average("pct_cola_anterior", 12)
    frame["pct_cola_media_24h"] = moving_average("pct_cola_anterior", 48)
    frame["ocupacion_media_2h"] = moving_average("pct_ocupacion_robot_anterior", 4)
    frame["ordenios_media_2h"] = moving_average("total_ordenios_anterior", 4)

    farm_queue = frame.groupby("bloque_tiempo")[data.target].mean().sort_index()
    farm_previous = farm_queue.shift(1).where(
        farm_queue.index.to_series().diff() == pd.Timedelta("30min")
    )
    frame["pct_cola_granja_anterior"] = frame["bloque_tiempo"].map(farm_previous)
    frame["hora_sin"] = np.sin(2 * np.pi * frame["hora"] / 24)
    frame["hora_cos"] = np.cos(2 * np.pi * frame["hora"] / 24)
    frame = frame.sort_values(["bloque_tiempo", "ms"]).reset_index(drop=True)

    if machine_isolated:
        frame = _set_single_machine_categories(frame)
    features = pd.get_dummies(
        frame, columns=["ms", "temporada"], dtype="float32"
    ).drop(columns=[data.target, "hay_cola", "bloque_tiempo", "__row_id__"])
    row_ids = frame["__row_id__"].to_numpy(dtype=np.int64)
    if not features.select_dtypes(exclude="number").empty:
        raise ValueError("La preparación de variables MLP produjo columnas no numéricas.")
    return features, row_ids


def _predict_mlp(data: TestData, model, machine_isolated: bool = False):
    features, row_ids = _prepare_mlp_features(data, machine_isolated)
    expected_columns = getattr(model, "feature_names_in_", None)
    if expected_columns is not None:
        missing = set(expected_columns) - set(features.columns)
        if missing:
            raise ValueError(
                f"Faltan variables requeridas por el MLP: {sorted(missing)}."
            )
        features = features.reindex(columns=expected_columns)
    expected_count = getattr(model, "n_features_in_", features.shape[1])
    if features.shape[1] != expected_count:
        raise ValueError(
            f"MLP: se esperaban {expected_count} variables, "
            f"pero la preparación produjo {features.shape[1]}."
        )

    is_test = row_ids >= data.validation_end
    scores = model.predict_proba(features.loc[is_test])[:, 1]
    return pd.Series(scores, index=row_ids[is_test]), features.shape[1]


# --------------------------------------------------------------------------
# API pública
# --------------------------------------------------------------------------
def prepare_models(
    data: TestData,
    verbose: bool = True,
    *,
    machine_isolated: bool = False,
):
    """Carga los 5 modelos y genera sus predicciones sobre test.

    ``machine_isolated`` activa el preprocesamiento para inferencia con una sola
    máquina. Por defecto conserva la ruta de evaluación global.

    Devuelve:
        models: dict nombre -> modelo
        predictions: dict nombre -> pd.Series (índice = __row_id__ de la fila objetivo)
    """
    if machine_isolated and data.full_data["ms"].nunique(dropna=False) != 1:
        raise ValueError(
            "La evaluación aislada requiere datos de exactamente una máquina."
        )

    models = {
        name: _load_model(data.models_path, filename)
        for name, filename in MODEL_FILES.items()
    }
    mlp_path = data.models_path / MLP_MODEL_FILE
    if not mlp_path.exists():
        raise FileNotFoundError(f"No se encontró el modelo requerido: {mlp_path}")
    models["MLPClassifier"] = joblib.load(mlp_path)

    predictions = {}
    sequence_columns, sequence_values = _build_sequence_values(data)
    predictions["GRU"], gru_shape = _predict_gru(
        data, models["GRU"], sequence_columns, sequence_values
    )
    predictions["TCN"], tcn_shape = _predict_tcn(
        data, models["TCN"], sequence_columns, sequence_values
    )
    del sequence_values

    predictions["LSTM"], lstm_shape = _predict_lstm(
        data, models["LSTM"], machine_isolated
    )
    predictions["Regresión logística"], n_logistic = _predict_logistic(
        data, models["Regresión logística"], machine_isolated
    )
    predictions["MLPClassifier"], n_mlp = _predict_mlp(
        data, models["MLPClassifier"], machine_isolated
    )

    if verbose:
        print("Variables de entrada:", {
            "Regresión logística": n_logistic,
            "LSTM": lstm_shape,
            "GRU": gru_shape,
            "TCN": tcn_shape,
            "MLPClassifier": n_mlp,
        })
        print(f"Horizonte: GRU={data.gru_horizon}, LSTM={data.lstm_horizon}, TCN=1 "
              "(1 = siguiente bloque, 48 = día siguiente)")
        print("Filas de test con predicción por modelo:", {
            name: len(values) for name, values in predictions.items()
        })
    return models, predictions


def common_test_rows(data: TestData, predictions: dict) -> np.ndarray:
    """Filas de test para las que todos los modelos tienen predicción."""
    common = set(data.test_rows.tolist())
    for values in predictions.values():
        common.intersection_update(values.index.tolist())
    if not common:
        raise ValueError("No hay filas de test comunes para comparar los modelos.")
    return np.asarray(sorted(common), dtype=np.int64)
