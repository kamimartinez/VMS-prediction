import sys
IN_COLAB = "google.colab" in sys.modules
try:
  from model_base import BaseModel              # notebooks/modeling en sys.path
except ImportError:
  from modeling.model_base import BaseModel
import numpy as np
import pandas as pd
import tensorflow as tf
from numpy.lib.stride_tricks import sliding_window_view
from tensorflow.keras import Input, Sequential
from tensorflow.keras.layers import GRU, Bidirectional, Dense, Dropout, LayerNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight


class GRUModel(BaseModel):
  """
  Red recurrente GRU (Cho et al., 2014) para pct_posible_cola.

  Tiene su propia preparacion de datos (ventanas 3D por robot; la ventana termina
  en t-horizon y la etiqueta es la del bloque t) y su propio escalado ajustado
  solo con train. No depende de TCNModel.
    horizon=1  -> siguiente bloque (30 min)
    horizon=48 -> mismo bloque del dia siguiente (24 h); es el que usa el demo.

  task="regression"     -> pct_posible_cola (0 a 1), salida sigmoide + MSE.  (default)
  task="classification" -> hay_cola (pct_posible_cola > threshold), salida sigmoide + BCE.

  Flujo esperado (split cronologico 70/15/15, igual que Diseno de Pruebas):
      gru = GRUModel(task="regression", window=12)
      X_seq, y_seq, meta = gru.prepare(df, df["pct_posible_cola"], horizon=48)
      tr, va, te = gru.split_temporal(df, meta)        # 70 / 15 / 15 por fila del dataset
      X_tr, X_va, X_te = gru.scale(X_seq[tr], X_seq[va], X_seq[te])   # scaler ajustado SOLO con train
      model = gru.compile(input_shape=X_tr.shape[1:], v="custom", units=32, layers=1)
      history = model.fit(X_tr, y_seq[tr], validation_data=(X_va, y_seq[va]),
                          epochs=50, batch_size=128, callbacks=[...])
      # el test (te) se usa una sola vez, con el modelo final
  """

  def __init__(self, task="regression", window=48, threshold=0.5, learning_rate=1e-3):
    if task not in ("classification", "regression"):
      raise ValueError("task debe ser 'classification' o 'regression'.")
    self.task = task
    self.window = window
    self.threshold = threshold
    self.learning_rate = learning_rate
    self.scaler = None
    self.feature_names_ = None
    self.versions = {
      "base": self.__compile_gru_v1,
      "norm": self.__compile_gru_v2,
      "bi": self.__compile_gru_v3,
    }

  # ------------------------------------------------------------------ #
  # Preparacion de datos
  # ------------------------------------------------------------------ #
  def prepare(
      self,
      X,
      y=None,
      window=None,
      shift_target=True,
      horizon=1,
      ms_col="ms",
      time_col="bloque_tiempo",
      step_minutes=30,
      check_continuity=True,
      feature_cols=None,
      meta_extra=("hubo_ordenios",),
  ):
    """
    Arma ventanas 3D por robot: X_seq con forma (N, window, F).

    Parameters
    ----------
    X : pd.DataFrame
        Debe incluir las columnas `ms` y `bloque_tiempo`. El resto de columnas
        (o `feature_cols`) son las entradas. `temporada` (texto) se codifica
        en one-hot con categorias fijas; si existe `hora` se agregan hora_sin/hora_cos.
    y : array-like o pd.Series, opcional
        Objetivo alineado por posicion con X (pct_posible_cola).
    shift_target : bool, default=True
        True  -> la ventana termina en el bloque t-1 y la etiqueta es la del bloque t
                 (obligatorio con el dataset de serie de tiempo para no filtrar informacion).
        False -> la ventana termina en t. Usar solo si X no tiene variables mecanicas
                 del mismo bloque (p. ej. dataset de regresion).
    horizon : int, default=1
        Solo con shift_target=True. Cuántos bloques adelante del final de la ventana
        está el bloque objetivo: la ventana termina en t-horizon y la etiqueta es la
        del bloque t. 1 = siguiente bloque (30 min); 48 = mismo bloque del día
        siguiente (24 h).
    check_continuity : bool
        Descarta ventanas que cruzan huecos de tiempo (necesario en el dataset de
        regresion, que tiene huecos entre bloques).

    Returns
    -------
    X_seq : np.ndarray float32, (N, window, F)
    y_seq : np.ndarray float32, (N,) o None si no se paso y
    meta  : pd.DataFrame con ms, bloque_tiempo (del bloque objetivo) y meta_extra.
            Todo viene ordenado cronologicamente por el bloque objetivo, listo para
            split_temporal().
    """
    window = window or self.window
    horizon = int(horizon)
    if horizon < 1:
      raise ValueError("horizon debe ser >= 1.")
    if horizon != 1 and not shift_target:
      raise ValueError("horizon > 1 solo se puede usar con shift_target=True.")
    if not isinstance(X, pd.DataFrame):
      raise TypeError("X debe ser un DataFrame con las columnas 'ms' y 'bloque_tiempo'.")
    for c in (ms_col, time_col):
      if c not in X.columns:
        raise ValueError(f"Falta la columna '{c}' en X.")

    df = X.copy().reset_index(drop=True)
    if y is not None:
      df["__y__"] = np.asarray(y, dtype=float).ravel()
    df[time_col] = pd.to_datetime(df[time_col])

    # Codificaciones sin fuga (no dependen de train/test)
    if "temporada" in df.columns and df["temporada"].dtype == object:
      cats = ["invierno", "primavera", "verano", "otoño"]
      vals = df["temporada"].str.lower().str.strip()
      unknown = set(vals.dropna().unique()) - set(cats)
      if unknown:
        raise ValueError(f"Valores de temporada no reconocidos: {unknown}")
      dummies = pd.get_dummies(pd.Categorical(vals, categories=cats), prefix="temp").astype(np.float32)
      dummies.index = df.index
      df = pd.concat([df.drop(columns="temporada"), dummies], axis=1)
    if "hora" in df.columns:
      df["hora_sin"] = np.sin(2 * np.pi * df["hora"] / 24)
      df["hora_cos"] = np.cos(2 * np.pi * df["hora"] / 24)

    excluded = {ms_col, time_col, "__y__"}
    if feature_cols is None:
      feature_cols = [c for c in df.columns if c not in excluded]
    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
      raise ValueError(f"Columnas no numericas en las entradas: {non_numeric}")
    self.feature_names_ = list(feature_cols)

    meta_cols = [c for c in meta_extra if c in df.columns]
    step = np.timedelta64(step_minutes, "m")

    Xs, ys, metas = [], [], []
    for robot, g in df.sort_values([ms_col, time_col]).groupby(ms_col, sort=False):
      n = len(g)
      if n < window + horizon:
        continue
      feats = g[feature_cols].to_numpy(dtype=np.float32)
      times = g[time_col].to_numpy()

      # (n-W+1, F, W) -> (n-W+1, W, F)
      wins = sliding_window_view(feats, window, axis=0).transpose(0, 2, 1)

      if shift_target:
        # la ventana cubre [start, start+window-1]; el objetivo está `horizon` bloques después
        start = np.arange(0, n - window - horizon + 1)
        tgt = start + window - 1 + horizon
      else:
        start = np.arange(0, n - window + 1)
        tgt = start + window - 1

      valid = np.ones(len(start), dtype=bool)
      if check_continuity:
        gap = np.r_[0, (np.diff(times) != step).astype(np.int64)]
        cs = np.cumsum(gap)
        valid &= (cs[tgt] - cs[start]) == 0

      if y is not None:
        y_vals = g["__y__"].to_numpy()[tgt]
        valid &= ~np.isnan(y_vals)

      start, tgt = start[valid], tgt[valid]
      if len(start) == 0:
        continue

      Xs.append(wins[start])
      if y is not None:
        ys.append(g["__y__"].to_numpy()[tgt])
      m = pd.DataFrame({ms_col: robot, time_col: times[tgt]})
      for c in meta_cols:
        m[c] = g[c].to_numpy()[tgt]
      metas.append(m)

    if not Xs:
      raise ValueError("No se pudo armar ninguna ventana; revisa window y la continuidad.")

    X_seq = np.concatenate(Xs, axis=0).astype(np.float32)
    meta = pd.concat(metas, ignore_index=True)
    order = np.argsort(meta[time_col].to_numpy(), kind="stable")
    X_seq = X_seq[order]
    meta = meta.iloc[order].reset_index(drop=True)

    y_seq = None
    if y is not None:
      y_seq = np.concatenate(ys, axis=0)[order].astype(np.float32)
      if self.task == "classification":
        y_seq = (y_seq > self.threshold).astype(np.float32)

    return X_seq, y_seq, meta

  def scale(self, X_train, *others):
    """Ajusta imputer (mediana) + StandardScaler solo con train y lo aplica a train y a los demas conjuntos 3D."""
    n_feat = X_train.shape[-1]
    # Igual que BaseModeling: imputer (mediana) + StandardScaler, pero ajustado solo con train.
    # La imputacion es necesaria: produccion_promedio es NaN en los bloques sin ordenios.
    self.scaler = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ]).fit(X_train.reshape(-1, n_feat))

    def _tr(A):
      return self.scaler.transform(A.reshape(-1, n_feat)).reshape(A.shape).astype(np.float32)

    out = (_tr(X_train),) + tuple(_tr(A) for A in others)
    return out if others else out[0]

  # ------------------------------------------------------------------ #
  # Arquitectura
  # ------------------------------------------------------------------ #
  def compile(self, input_shape=(48, 27), output_shape=1, v="base", **cfg):
    """
    input_shape : (window, n_features), p. ej. X_train.shape[1:]
    v           : "base" | "norm" | "bi" (versiones fijas) o "custom" (configurable,
                  para la escalera de experimentos; ver build_custom).
    **cfg       : solo con v="custom": units, layers, dropout, dense, norm, bidirectional.
    """
    if len(input_shape) != 2:
      raise ValueError("input_shape debe ser (window, n_features).")
    if v == "custom":
      model = self.build_custom(tuple(input_shape), output_shape, **cfg)
    elif v in self.versions:
      model = self.versions[v](tuple(input_shape), output_shape)
    else:
      raise ValueError(f"Version '{v}' not recognized.")
    self.__compile_model(model)
    return model

  def build_custom(self, input_shape, output_shape=1, units=32, layers=1, dropout=0.0,
                   dense=0, norm=False, bidirectional=False):
    """
    GRU configurable para la escalera de experimentos (de lo simple a lo complejo).

    units         : unidades de la primera capa GRU.
    layers        : capas GRU apiladas; cada capa extra tiene la mitad de unidades
                    (64 -> 32), siguiendo la reduccion progresiva de Das (2023).
    dropout       : Dropout despues de cada capa GRU (0 = sin dropout).
    dense         : neuronas de una capa Dense(ReLU) antes de la salida (0 = sin capa).
    norm          : LayerNormalization despues de cada capa GRU.
    bidirectional : la primera capa GRU es bidireccional. Es valido porque toda la
                    ventana es pasado (termina en t-1).

    E0 (GRU minima) : units=32, layers=1  -> GRU(32) -> Dense(1, sigmoid)
    Ref (modelo v1) : units=64, layers=2, dropout=0.2, dense=32  (igual a v="base")
    """
    if layers < 1:
      raise ValueError("layers debe ser >= 1.")
    name = f"gru_u{units}_l{layers}" + (f"_d{dropout:g}" if dropout else "") \
        + (f"_dense{dense}" if dense else "") + ("_norm" if norm else "") + ("_bi" if bidirectional else "")
    model = Sequential(name=name.replace(".", ""))
    model.add(Input(shape=input_shape))
    for i in range(layers):
      n = max(units // (2 ** i), 1)
      gru = GRU(n, return_sequences=(i < layers - 1))
      model.add(Bidirectional(gru) if (bidirectional and i == 0) else gru)
      if norm:
        model.add(LayerNormalization())
      if dropout > 0:
        model.add(Dropout(dropout))
    if dense > 0:
      model.add(Dense(dense, activation="relu"))
    model.add(Dense(output_shape, activation="sigmoid"))
    return model

  # ------------------------------------------------------------------ #
  # Split cronologico 70 / 15 / 15
  # ------------------------------------------------------------------ #
  def split_temporal(self, df, meta, train_frac=0.70, val_frac=0.15,
                     ms_col="ms", time_col="bloque_tiempo"):
    """
    Divide las ventanas en train / val / test igual que Diseno de Pruebas y que la LSTM:
    se ordena el dataset por (bloque_tiempo, ms) y se corta por fila en 70 % / 15 % / 15 %.
    Cada ventana se asigna al conjunto de la fila de su bloque OBJETIVO (t), por lo que
    el test queda con exactamente los mismos bloques que el de los demas modelos,
    sin importar el largo de la ventana. La ventana de un bloque de val/test puede traer
    historia del periodo anterior como entrada; eso no es fuga porque ya ocurrio.

    Returns
    -------
    tr, va, te : arreglos de indices sobre X_seq / y_seq / meta.
    """
    d = df[[ms_col, time_col]].copy()
    d[time_col] = pd.to_datetime(d[time_col])
    d = d.sort_values([time_col, ms_col], kind="stable").reset_index(drop=True)
    if d.duplicated([ms_col, time_col]).any():
      raise ValueError("Hay pares (ms, bloque_tiempo) repetidos en el dataset.")
    n = len(d)
    n_tr, n_va = int(n * train_frac), int(n * (train_frac + val_frac))
    d["__pos__"] = np.arange(n)

    m = meta[[ms_col, time_col]].copy()
    m[time_col] = pd.to_datetime(m[time_col])
    pos = m.merge(d, on=[ms_col, time_col], how="left")["__pos__"].to_numpy()
    if np.isnan(pos).any():
      raise ValueError("Hay ventanas cuyo bloque objetivo no esta en el dataset.")

    tr = np.where(pos < n_tr)[0]
    va = np.where((pos >= n_tr) & (pos < n_va))[0]
    te = np.where(pos >= n_va)[0]
    self.split_info_ = {
        "filas": {"train": n_tr, "val": n_va - n_tr, "test": n - n_va},
        "cortes": {"inicio_val": d[time_col].iloc[n_tr], "inicio_test": d[time_col].iloc[n_va]},
        "ventanas": {"train": len(tr), "val": len(va), "test": len(te)},
    }
    return tr, va, te

  def __compile_model(self, model):
    # clipnorm evita gradientes explosivos en redes recurrentes
    optimizer = Adam(learning_rate=self.learning_rate, clipnorm=1.0)
    if self.task == "classification":
      model.compile(
          optimizer=optimizer,
          loss="binary_crossentropy",
          metrics=[
              "accuracy",
              tf.keras.metrics.AUC(name="auc"),
              tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
              tf.keras.metrics.Precision(name="precision"),
              tf.keras.metrics.Recall(name="recall"),
          ],
      )
    else:
      model.compile(
          optimizer=optimizer,
          loss="mse",
          metrics=[
              tf.keras.metrics.MeanAbsoluteError(name="mae"),
              tf.keras.metrics.RootMeanSquaredError(name="rmse"),
          ],
      )

  # Nota: no se usa recurrent_dropout para conservar la implementacion cuDNN (GPU en Colab).
  def __compile_gru_v1(self, input_shape, output_shape):
    """Base: dos capas GRU apiladas (64 -> 32) con Dropout."""
    return Sequential([
        Input(shape=input_shape),
        GRU(64, return_sequences=True),
        Dropout(0.2),
        GRU(32),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(output_shape, activation="sigmoid"),
    ], name="gru_base")

  def __compile_gru_v2(self, input_shape, output_shape):
    """Norm: como base + LayerNormalization y regularizacion L2 en la cabeza."""
    return Sequential([
        Input(shape=input_shape),
        GRU(64, return_sequences=True),
        LayerNormalization(),
        Dropout(0.3),
        GRU(32),
        LayerNormalization(),
        Dropout(0.3),
        Dense(32, activation="relu", kernel_regularizer=l2(1e-4)),
        Dropout(0.2),
        Dense(output_shape, activation="sigmoid"),
    ], name="gru_norm")

  def __compile_gru_v3(self, input_shape, output_shape):
    """
    Bi: GRU bidireccional sobre la ventana. Es valido porque toda la ventana
    es pasado (termina en t-1); no ve el bloque que se predice.
    """
    return Sequential([
        Input(shape=input_shape),
        Bidirectional(GRU(48, return_sequences=True)),
        Dropout(0.2),
        GRU(32),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(output_shape, activation="sigmoid"),
    ], name="gru_bi")

  # ------------------------------------------------------------------ #
  # Utilidades para el desbalance de clases
  # ------------------------------------------------------------------ #
  def class_weights(self, y_train):
    """Pesos 'balanced' para model.fit(class_weight=...). Devuelve None en regresion."""
    if self.task != "classification":
      return None
    y = np.asarray(y_train).ravel().astype(int)
    classes = np.unique(y)
    if len(classes) < 2:
      return None
    w = compute_class_weight("balanced", classes=classes, y=y)
    return {int(c): float(v) for c, v in zip(classes, w)}

  def best_threshold(self, model, X_val, y_val, grid=None):
    """
    Busca el umbral que maximiza F1 en un conjunto de VALIDACION (nunca en test).
    En regresion convierte y_val con self.threshold para definir hay_cola.
    Devuelve (umbral, f1).
    """
    grid = np.arange(0.05, 0.96, 0.01) if grid is None else grid
    y_true = (np.asarray(y_val).ravel() > self.threshold).astype(int) \
        if self.task == "regression" else np.asarray(y_val).ravel().astype(int)
    probs = model.predict(X_val, verbose=0).ravel()
    scores = [f1_score(y_true, (probs >= t).astype(int), zero_division=0) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])
