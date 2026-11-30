import { useMemo, useState } from "react";

const percent = (value) => `${Math.round(value * 100)}%`;
const number = (value, digits = 3) =>
  value == null || Number.isNaN(Number(value)) ? "—" : Number(value).toFixed(digits);

function formatShortDateTime(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const dd = String(d.getDate()).padStart(2, "0");
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const hh = String(d.getHours()).padStart(2, "0");
  const min = String(d.getMinutes()).padStart(2, "0");
  return `${dd}-${mm} ${hh}:${min}`;
}

function downloadGruCsv(rows, thresholdPct) {
  const header = "maquina,bloque_tiempo,cola_estimada_pct,prediccion";
  const lines = rows.map(
    (r) =>
      `${r.machine},${r.time},${r.queue_pct.toFixed(2)},${
        r.queue_pct >= thresholdPct ? "HABRA_COLA" : "SIN_COLA"
      }`,
  );
  const url = URL.createObjectURL(
    new Blob([[header, ...lines].join("\n")], { type: "text/csv;charset=utf-8" }),
  );
  Object.assign(document.createElement("a"), {
    href: url,
    download: "gru-pronostico-30min-24h.csv",
  }).click();
  URL.revokeObjectURL(url);
}

function DivergentImpactChart({ rows, error }) {
  const [showAll, setShowAll] = useState(false);
  const hasWald = rows?.some((r) => r.wald_z != null);
  const [metric, setMetric] = useState("auto");

  if (error) {
    return (
      <p className="muted small">No se pudo calcular el impacto: {error}</p>
    );
  }
  if (!rows?.length) {
    return (
      <p className="muted small">
        No hay variables disponibles para mostrar el impacto.
      </p>
    );
  }

  const activeMetric =
    metric === "auto" ? (hasWald ? "wald_z" : "coefficient") : metric;

  const sorted = [...rows]
    .map((r) => ({
      ...r,
      val: Number(r[activeMetric] ?? r.coefficient ?? 0),
    }))
    .filter((r) => Number.isFinite(r.val))
    .sort((a, b) => Math.abs(b.val) - Math.abs(a.val));

  const visible = showAll ? sorted : sorted.slice(0, 15);
  const maxAbs = Math.max(
    ...visible.map((r) => Math.abs(r.val)),
    1e-6,
  );

  return (
    <div className="divergent-wrap">
      <div className="divergent-toolbar">
        <div className="divergent-legend small">
          <span className="leg-item">
            <i className="leg-box neg" /> Disminuye probabilidad de cola (−)
          </span>
          <span className="leg-item">
            <i className="leg-box pos" /> Aumenta probabilidad de cola (+)
          </span>
        </div>
        {hasWald && (
          <div className="metric-toggle" role="group" aria-label="Métrica">
            <button
              type="button"
              className={`pill-btn${activeMetric === "wald_z" ? " active" : ""}`}
              onClick={() => setMetric("wald_z")}
            >
              z de Wald
            </button>
            <button
              type="button"
              className={`pill-btn${activeMetric === "coefficient" ? " active" : ""}`}
              onClick={() => setMetric("coefficient")}
            >
              Coeficiente
            </button>
          </div>
        )}
      </div>

      <div
        className="divergent-chart"
        role="img"
        aria-label="Gráfica de barras divergente de importancia de variables"
      >
        {visible.map((row) => {
          const pctWidth = (Math.abs(row.val) / maxAbs) * 50;
          const isPos = row.val >= 0;
          const formattedVal = `${isPos ? "+" : ""}${row.val.toFixed(2)}`;
          return (
            <div
              className="div-row"
              key={row.variable}
              title={`${row.variable}: ${activeMetric}=${row.val.toFixed(4)} | coef=${number(row.coefficient)} | p=${number(row.p_value)}`}
            >
              <div className="div-label">
                <span className="div-name">{row.variable}</span>
                {row.significant && (
                  <span className="sig-badge" title="Estadísticamente significativa (p < 0.05)">
                    *
                  </span>
                )}
              </div>
              <div className="div-track">
                <div className="div-zero" />
                {isPos ? (
                  <>
                    <div
                      className="div-bar pos"
                      style={{ left: "50%", width: `${pctWidth}%` }}
                    />
                    <span
                      className="div-val pos"
                      style={{ left: `calc(50% + ${pctWidth}% + 6px)` }}
                    >
                      {formattedVal}
                    </span>
                  </>
                ) : (
                  <>
                    <div
                      className="div-bar neg"
                      style={{ right: "50%", width: `${pctWidth}%` }}
                    />
                    <span
                      className="div-val neg"
                      style={{ right: `calc(50% + ${pctWidth}% + 6px)` }}
                    >
                      {formattedVal}
                    </span>
                  </>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {sorted.length > 15 && (
        <div className="divergent-more">
          <button
            type="button"
            className="btn-outline quiet"
            onClick={() => setShowAll((v) => !v)}
          >
            {showAll
              ? "Mostrar top 15 variables"
              : `Mostrar todas las variables (${sorted.length})`}
          </button>
        </div>
      )}
    </div>
  );
}

function ImpactTable({ rows, error }) {
  if (error || !rows?.length) return null;
  return (
    <details className="impact-details">
      <summary className="small muted">Ver tabla completa de coeficientes ({rows.length} variables)</summary>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Variable</th>
              <th>Coeficiente</th>
              <th>z de Wald</th>
              <th>p-valor</th>
              <th>Significativa</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.variable}>
                <td>{row.variable}</td>
                <td>{number(row.coefficient)}</td>
                <td>{number(row.wald_z)}</td>
                <td>{number(row.p_value)}</td>
                <td>
                  {row.significant == null
                    ? "—"
                    : row.significant
                      ? "Sí"
                      : "No"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

function GruMachineChart({ machine, chart, gru }) {
  const [hoverTime, setHoverTime] = useState(null);

  const series = useMemo(() => {
    const filterMachine = (arr = []) =>
      arr
        .filter((p) => p.machine === machine)
        .map((p) => ({ ...p, ms: new Date(p.time).getTime() }))
        .sort((a, b) => a.ms - b.ms);

    return {
      day1Actual: filterMachine(chart?.day1_actual),
      day2Actual: filterMachine(chart?.day2_actual),
      day2Forecast: filterMachine(chart?.day2_forecast),
      day3Forecast: filterMachine(chart?.day3_forecast),
    };
  }, [chart, machine]);

  const allPoints = [
    ...series.day1Actual,
    ...series.day2Actual,
    ...series.day2Forecast,
    ...series.day3Forecast,
  ];

  if (!allPoints.length) return null;

  const minMs = Math.min(...allPoints.map((p) => p.ms));
  const maxMs = Math.max(...allPoints.map((p) => p.ms));
  const spanMs = Math.max(maxMs - minMs, 30 * 60 * 1000);

  const W = 820;
  const H = 270;
  const pad = { left: 46, right: 18, top: 24, bottom: 42 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xOf = (ms) => pad.left + ((ms - minMs) / spanMs) * plotW;
  const yOf = (pctVal) =>
    pad.top + (1 - Math.min(100, Math.max(0, pctVal)) / 100) * plotH;

  const buildPath = (pts) => {
    if (!pts.length) return "";
    let d = "";
    pts.forEach((pt, idx) => {
      const gap = idx > 0 && pt.ms - pts[idx - 1].ms > 45 * 60 * 1000;
      d += `${idx === 0 || gap ? "M" : "L"}${xOf(pt.ms).toFixed(1)} ${yOf(pt.queue_pct).toFixed(1)} `;
    });
    return d.trim();
  };

  // X-axis ticks every 6 hours
  const ticks = [];
  const sixHours = 6 * 3600 * 1000;
  const firstTick = Math.ceil(minMs / sixHours) * sixHours;
  for (let t = firstTick; t <= maxMs; t += sixHours) {
    ticks.push(t);
  }

  // Day separators
  const dayMarkers = [];
  if (gru?.day2_date) {
    dayMarkers.push({
      ms: new Date(`${gru.day2_date}T00:00:00`).getTime(),
      label: `Día 2 (${gru.day2_date})`,
    });
  }
  if (gru?.day3_date) {
    dayMarkers.push({
      ms: new Date(`${gru.day3_date}T00:00:00`).getTime(),
      label: `Día 3 (${gru.day3_date})`,
    });
  }

  const uniqueTimes = [...new Set(allPoints.map((p) => p.ms))].sort(
    (a, b) => a - b,
  );

  const handleMouseMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    const targetMs = minMs + ((relX - pad.left) / plotW) * spanMs;
    if (relX < pad.left || relX > W - pad.right) {
      setHoverTime(null);
      return;
    }
    let nearest = uniqueTimes[0];
    let bestDist = Infinity;
    for (const t of uniqueTimes) {
      const dist = Math.abs(t - targetMs);
      if (dist < bestDist) {
        bestDist = dist;
        nearest = t;
      }
    }
    setHoverTime(nearest);
  };

  const findAt = (arr, ms) => arr.find((p) => p.ms === ms);
  const hoverData =
    hoverTime != null
      ? {
          iso: new Date(hoverTime).toISOString(),
          d1Real: findAt(series.day1Actual, hoverTime)?.queue_pct,
          d2Real: findAt(series.day2Actual, hoverTime)?.queue_pct,
          d2Pred: findAt(series.day2Forecast, hoverTime)?.queue_pct,
          d3Pred: findAt(series.day3Forecast, hoverTime)?.queue_pct,
        }
      : null;

  const modelThr = gru?.model_threshold_pct ?? 36;
  const realThr = gru?.real_threshold_pct ?? 50;

  return (
    <div className="queue-chart-full">
      <div className="queue-chart-head">
        <b>Máquina {machine}: historial, evaluación y predicción futura</b>
        {hoverData ? (
          <span className="small chart-hover-readout">
            <b>{formatShortDateTime(hoverData.iso)}</b>
            {hoverData.d1Real != null && ` · Día 1 real: ${hoverData.d1Real.toFixed(1)}%`}
            {hoverData.d2Real != null && ` · Día 2 real: ${hoverData.d2Real.toFixed(1)}%`}
            {hoverData.d2Pred != null && ` · Día 2 pred: ${hoverData.d2Pred.toFixed(1)}%`}
            {hoverData.d3Pred != null && ` · Día 3 pred: ${hoverData.d3Pred.toFixed(1)}%`}
          </span>
        ) : (
          <span className="small muted">Pasa el cursor sobre la gráfica para ver cada bloque de 30 min</span>
        )}
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Máquina ${machine}: historial, evaluación y predicción futura`}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverTime(null)}
      >
        {[0, 25, 50, 75, 100].map((v) => (
          <g key={v}>
            <line
              x1={pad.left}
              y1={yOf(v)}
              x2={W - pad.right}
              y2={yOf(v)}
              className="chart-grid"
            />
            <text
              x={pad.left - 8}
              y={yOf(v) + 4}
              textAnchor="end"
              className="chart-axis-text"
            >
              {v}%
            </text>
          </g>
        ))}

        {ticks.map((t) => (
          <g key={t}>
            <line
              x1={xOf(t)}
              y1={pad.top}
              x2={xOf(t)}
              y2={H - pad.bottom}
              className="chart-grid-v"
            />
            <text
              x={xOf(t)}
              y={H - pad.bottom + 16}
              textAnchor="middle"
              className="chart-axis-text"
            >
              {formatShortDateTime(t)}
            </text>
          </g>
        ))}

        {dayMarkers.map(
          (m) =>
            m.ms >= minMs &&
            m.ms <= maxMs && (
              <g key={m.label}>
                <line
                  x1={xOf(m.ms)}
                  y1={pad.top}
                  x2={xOf(m.ms)}
                  y2={H - pad.bottom}
                  className="chart-day-sep"
                />
                <text
                  x={xOf(m.ms) + 5}
                  y={pad.top + 12}
                  className="chart-day-label"
                >
                  {m.label}
                </text>
              </g>
            ),
        )}

        {/* Threshold reference lines matching lstm_2.ipynb */}
        <line
          x1={pad.left}
          y1={yOf(modelThr)}
          x2={W - pad.right}
          y2={yOf(modelThr)}
          className="chart-thr-model"
        />
        <line
          x1={pad.left}
          y1={yOf(realThr)}
          x2={W - pad.right}
          y2={yOf(realThr)}
          className="chart-thr-real"
        />

        {/* Series paths */}
        {series.day1Actual.length > 0 && (
          <path d={buildPath(series.day1Actual)} className="chart-d1-actual" />
        )}
        {series.day2Forecast.length > 0 && (
          <path d={buildPath(series.day2Forecast)} className="chart-d2-forecast" />
        )}
        {series.day2Actual.length > 0 && (
          <path d={buildPath(series.day2Actual)} className="chart-d2-actual" />
        )}
        {series.day3Forecast.length > 0 && (
          <path d={buildPath(series.day3Forecast)} className="chart-d3-forecast" />
        )}

        {hoverTime != null && (
          <line
            x1={xOf(hoverTime)}
            y1={pad.top}
            x2={xOf(hoverTime)}
            y2={H - pad.bottom}
            className="chart-hover-line"
          />
        )}
      </svg>
    </div>
  );
}

function GruSection({ gru }) {
  const halfHourRows = gru?.half_hour_predictions || [];
  const chart = gru?.chart || {};
  const machines = useMemo(() => {
    const set = new Set([
      ...(chart.day1_actual || []).map((x) => x.machine),
      ...(chart.day2_actual || []).map((x) => x.machine),
      ...(chart.day2_forecast || []).map((x) => x.machine),
      ...(chart.day3_forecast || []).map((x) => x.machine),
      ...halfHourRows.map((x) => x.machine),
    ]);
    return [...set].sort();
  }, [chart, halfHourRows]);

  const [selectedMachine, setSelectedMachine] = useState("ALL");
  const filteredRows =
    selectedMachine === "ALL"
      ? halfHourRows
      : halfHourRows.filter((r) => r.machine === selectedMachine);
  const modelThr = gru?.model_threshold_pct ?? 36;
  const realThr = gru?.real_threshold_pct ?? 50;

  return (
    <>
      <div className="card block">
        <div className="block-head">
          <h3 className="serif">
            Historial, evaluación y pronóstico de las próximas 24 horas
          </h3>
          <span className="small muted">
            {gru?.day1_date && `Día 1: ${gru.day1_date}`}
            {gru?.day2_date && ` · Día 2: ${gru.day2_date}`}
            {gru?.day3_date && ` · Pronóstico 24 h: ${gru.day3_date}`}
          </span>
        </div>

        <div className="chart-legend-gru small">
          <span>
            <i className="leg-line d1" /> Día 1: datos reales
          </span>
          {gru?.day2_date && (
            <>
              <span>
                <i className="leg-line d2-pred" /> Día 2: predicción
              </span>
              <span>
                <i className="leg-line d2-real" /> Día 2: datos reales
              </span>
            </>
          )}
          <span>
            <i className="leg-line d3-pred" /> Día 3: predicción futura (30 min)
          </span>
          <span>
            <i className="leg-line thr-model" /> Umbral modelo ({modelThr.toFixed(0)}%)
          </span>
          <span>
            <i className="leg-line thr-real" /> Umbral cola real ({realThr.toFixed(0)}%)
          </span>
        </div>

        {machines.length ? (
          <div className="chart-stack">
            {machines.map((machine) => (
              <GruMachineChart
                key={machine}
                machine={machine}
                chart={chart}
                gru={gru}
              />
            ))}
          </div>
        ) : (
          <p className="muted small">
            No hay suficientes bloques para construir la gráfica.
          </p>
        )}
      </div>

      <div className="card block">
        <div className="block-head">
          <div>
            <h3 className="serif">
              Pronóstico por media hora · siguientes 24 horas ({gru?.forecast_day})
            </h3>
            <p className="muted small" style={{ margin: "4px 0 0" }}>
              {filteredRows.length} bloques de 30 minutos
            </p>
          </div>
          <div className="gru-actions">
            {machines.length > 1 && (
              <div className="metric-toggle" role="group" aria-label="Filtrar máquina">
                <button
                  type="button"
                  className={`pill-btn${selectedMachine === "ALL" ? " active" : ""}`}
                  onClick={() => setSelectedMachine("ALL")}
                >
                  Todas
                </button>
                {machines.map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={`pill-btn${selectedMachine === m ? " active" : ""}`}
                    onClick={() => setSelectedMachine(m)}
                  >
                    {m}
                  </button>
                ))}
              </div>
            )}
            {filteredRows.length > 0 && (
              <button
                type="button"
                className="btn-outline quiet"
                onClick={() => downloadGruCsv(filteredRows, modelThr)}
              >
                Descargar CSV
              </button>
            )}
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Máquina</th>
                <th>Bloque (30 min)</th>
                <th>Cola estimada</th>
                <th>Estado</th>
              </tr>
            </thead>
            <tbody>
              {filteredRows.map((row) => {
                const isQueue =
                  row.predicted_queue ?? row.queue_pct >= modelThr;
                return (
                  <tr key={`${row.machine}-${row.time}`}>
                    <td>{row.machine}</td>
                    <td>{formatShortDateTime(row.time)}</td>
                    <td>{row.queue_pct.toFixed(1)}%</td>
                    <td>
                      <span
                        className={`status-badge ${isQueue ? "cola" : "ok"}`}
                      >
                        {isQueue ? "HABRÁ COLA" : "SIN COLA"}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}

export default function Results({ result }) {
  const {
    summary = {},
    predictions = [],
    variable_impact,
    impact_error,
    gru,
  } = result;
  const isGru = summary.model === "gru";
  const impactSource = variable_impact?.[0]?.source;

  return (
    <section className="results" aria-label="Resultados">
      <h2 className="serif">
        Resultados de {isGru ? "GRU" : "Regresión logística"}
      </h2>
      <div className="kpis">
        <div className="card kpi main">
          <div className="label">Predicciones</div>
          <div className="serif big">
            {summary.prediction_rows ?? predictions.length}
          </div>
          <div>bloques procesados</div>
        </div>
        <div className="card kpi">
          <div className="label">Bloques con cola</div>
          <div className="serif big danger">
            {summary.predicted_queue_rows ?? 0}
          </div>
          <div className="muted">según el umbral del modelo</div>
        </div>
        <div className="card kpi">
          <div className="label">Promedio predicho</div>
          <div className="serif big">
            {summary.mean_score == null ? "—" : percent(summary.mean_score)}
          </div>
          <div className="muted">intensidad de cola</div>
        </div>
      </div>

      {isGru ? (
        <GruSection gru={gru} />
      ) : (
        <div className="card block">
          <div className="block-head">
            <h3 className="serif">
              Variables más importantes (gráfica divergente)
            </h3>
            <span className="small muted">
              {impactSource === "model_weights"
                ? "Pesos del modelo entrenado · ordenado por |valor|"
                : "Estadístico z de Wald · p < 0.05 (*) · ordenado por |valor|"}
            </span>
          </div>
          <DivergentImpactChart rows={variable_impact} error={impact_error} />
          <ImpactTable rows={variable_impact} error={impact_error} />
        </div>
      )}
    </section>
  );
}
