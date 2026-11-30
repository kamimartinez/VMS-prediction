import { useRef, useState } from "react";
import { CONFIG } from "../config.js";
import { formatSize, validateFiles } from "../utils/files.js";

export default function Uploader({
  files,
  model,
  alerts,
  loading,
  progress = 0,
  offline,
  onAdd,
  onModelChange,
  onRemove,
  onClear,
  onDismiss,
  onPredict,
  onCancel,
}) {
  const inputRef = useRef(null);
  const [over, setOver] = useState(false);

  const handle = async (list) => onAdd(await validateFiles([...list], files));
  const onDrop = (e) => {
    e.preventDefault();
    setOver(false);
    if (!loading) handle(e.dataTransfer.files);
  };
  const canRun = files.length > 0 && !loading && !offline;

  return (
    <section className="upload" aria-label="Carga de archivos">
      <div
        className={`drop${over ? " over" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
      >
        <svg
          className="waves"
          aria-hidden="true"
          viewBox="0 0 260 260"
          fill="none"
          stroke="#fff"
          strokeWidth="1.5"
        >
          {[40, 75, 110, 128].map((r) => (
            <circle key={r} cx="130" cy="130" r={r} />
          ))}
        </svg>
        <div className="up-icon" aria-hidden="true">
          <svg
            width="26"
            height="26"
            viewBox="0 0 24 24"
            fill="none"
            stroke="#fff"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M12 16V4M6 10l6-6 6 6M4 20h16" />
          </svg>
        </div>
        <div className="serif drop-title">Arrastra tus archivos aquí</div>
        <button
          type="button"
          className="btn-outline"
          onClick={() => inputRef.current.click()}
          disabled={loading}
        >
          Seleccionar archivos
        </button>
        <div className="small muted">
          Formatos aceptados: <b>{CONFIG.acceptedExt.join(" · ")}</b>
        </div>
        <input
          ref={inputRef}
          type="file"
          hidden
          multiple
          accept={CONFIG.acceptedExt.join(",")}
          onChange={(e) => {
            handle(e.target.files);
            e.target.value = "";
          }}
        />
      </div>

      <div className="card files">
        <fieldset className="model-picker" disabled={loading}>
          <legend className="label">Modelo</legend>
          <label className={model === "logistic_regression" ? "selected" : ""}>
            <input type="radio" name="model" value="logistic_regression" checked={model === "logistic_regression"} onChange={(e) => onModelChange(e.target.value)} />
            Regresión logística
          </label>
          <label className={model === "gru" ? "selected" : ""}>
            <input type="radio" name="model" value="gru" checked={model === "gru"} onChange={(e) => onModelChange(e.target.value)} />
            GRU
          </label>
        </fieldset>
        <div className="files-head">
          <div className="label">Archivos cargados · {files.length}</div>
          {files.length > 0 && (
            <button
              type="button"
              className="btn-outline quiet"
              onClick={onClear}
              disabled={loading}
            >
              Limpiar todo
            </button>
          )}
        </div>

        {alerts.map((a) => (
          <div key={a.id} role="alert" className={`alert ${a.kind}`}>
            <span>{a.text}</span>
            {a.retry && canRun && (
              <button type="button" className="link" onClick={onPredict}>
                Reintentar
              </button>
            )}
            <button
              type="button"
              className="link"
              aria-label="Cerrar aviso"
              onClick={() => onDismiss(a.id)}
            >
              ×
            </button>
          </div>
        ))}
        {offline && (
          <div role="alert" className="alert error">
            El servicio del modelo no está disponible. Intenta de nuevo en unos
            minutos.
          </div>
        )}

        {files.length === 0 && (
          <p className="muted small center">Aún no hay archivos cargados</p>
        )}
        {files.slice(0, 5).map(({ id, file }) => (
          <div className="file" key={id}>
            <b title={file.name}>{file.name}</b>
            <span>{formatSize(file.size)}</span>
            <button
              type="button"
              className="x"
              aria-label={`Eliminar ${file.name}`}
              onClick={() => onRemove(id)}
              disabled={loading}
            >
              ×
            </button>
          </div>
        ))}
        {files.length > 5 && (
          <div>
            <b title={"Other: "}>{`Otros archivos: ${files.length - 5}`}</b>
          </div>
        )}

        {loading && (
          <div role="status" aria-live="polite">
            <div className="progress-row small muted">
              <span>
                Analizando {files.length}{" "}
                {files.length === 1 ? "archivo" : "archivos"}…{" "}
                {progress > 0 ? `(${progress}%)` : ""}
              </span>
              {onCancel && (
                <button type="button" className="link" onClick={onCancel}>
                  Cancelar
                </button>
              )}
            </div>
            <div className="bar">
              {progress > 0 ? (
                <div className="bar-fill" style={{ width: `${Math.min(100, progress)}%` }} />
              ) : (
                <div className="bar-indeterminate" />
              )}
            </div>
          </div>
        )}
        <div className="grow" />
        <button
          type="button"
          className="btn"
          disabled={!canRun}
          onClick={onPredict}
        >
          {loading ? (
            <>
              <span className="spinner" aria-hidden="true" />
              Analizando…
            </>
          ) : (
            "Predecir las próximas 24 h →"
          )}
        </button>
      </div>
    </section>
  );
}
