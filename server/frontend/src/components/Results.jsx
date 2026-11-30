import { CONFIG } from "../config.js";
import { LABEL, downloadCsv, pct, statusOf, summarize, toHourly } from "../utils/results.js";

export default function Results({ blocks }) {
  const { total, colas, first } = summarize(blocks);
  const hours = toHourly(blocks);
  const rows = [0, 12, 24, 36].map((i) => blocks.slice(i, i + 12));

  return (
    <section className="results" aria-label="Resultados">
      <h2 className="serif">Resumen de las próximas 24 horas</h2>

      <div className="kpis">
        <div className="card kpi main">
          <svg className="waves" aria-hidden="true" viewBox="0 0 220 220" fill="none" stroke="#fff" strokeWidth="1.5">
            {[35, 65, 95, 108].map((r) => <circle key={r} cx="110" cy="110" r={r} />)}
          </svg>
          <div className="label">Primer bloque con cola</div>
          <div className="serif big">{first ? first.start : "—"}</div>
          <div>{first ? `${first.start} – ${first.end}` : "No se prevé cola"}</div>
        </div>
        <div className="card kpi">
          <div className="label">Bloques con cola</div>
          <div className="serif big danger">{colas}</div>
          <div className="muted">de {total} bloques de {CONFIG.blockMinutes} min</div>
        </div>
        <div className="card kpi">
          <div className="label">Bloques predichos</div>
          <div className="serif big">{total}</div>
          <div className="muted">Horizonte de 24 horas</div>
        </div>
      </div>

      <div className="card block">
        <div className="block-head">
          <h3 className="serif">Línea de tiempo</h3>
          <div className="legend small muted">
            <span><i className="dot cola" />Habrá cola</span>
            <span><i className="dot warn" />Sin cola, prob. ≥ {Math.round(CONFIG.warnThreshold * 100)}%</span>
            <span><i className="dot ok" />Sin cola</span>
          </div>
        </div>
        <div className="tl" role="img" aria-label={`${total} bloques de 30 minutos; ${colas} con cola`}>
          {rows.map((row, r) => (
            <div className="tl-row" key={r}>
              <em>{row[0]?.start}</em>
              {row.map((b, i) => <i key={i} className={`seg ${statusOf(b.prob)}`} title={`${b.start} – ${b.end} · ${pct(b.prob)}`} />)}
            </div>
          ))}
        </div>
        <div className="axis small muted" aria-hidden="true">
          {[0, 12, 24, 36].map((i) => <span key={i}>{blocks[i]?.start}</span>)}
          <span>{blocks[blocks.length - 1]?.end}</span>
        </div>
      </div>

      <div className="card block">
        <div className="block-head">
          <h3 className="serif">Desglose por hora</h3>
          <button type="button" className="btn-outline" onClick={() => downloadCsv(blocks)}>Descargar resultados .csv ↓</button>
        </div>
        <ul className="hours">
          {hours.map((h, i) => {
            const s = statusOf(h.prob);
            return (
              <li key={i} className={`hour ${s}`}>
                <b>{h.start} – {h.end}</b>
                <span>{LABEL[s]} ({pct(h.prob)})</span>
              </li>
            );
          })}
        </ul>
      </div>
    </section>
  );
}
