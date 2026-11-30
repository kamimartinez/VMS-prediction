import { CONFIG } from "../config.js";

export const statusOf = (p) => (p >= CONFIG.threshold ? "cola" : p >= CONFIG.warnThreshold ? "warn" : "ok");
export const pct = (p) => `${Math.round(p * 100)}%`;
export const LABEL = { cola: "HABRÁ COLA", warn: "SIN COLA", ok: "SIN COLA" };

export function summarize(blocks) {
  const colas = blocks.filter((b) => b.prob >= CONFIG.threshold);
  return { total: blocks.length, colas: colas.length, first: colas[0] ?? null };
}

/** Agrupa de a pares (2 bloques de 30 min → 1 hora). */
export function toHourly(blocks) {
  const out = [];
  for (let i = 0; i + 1 < blocks.length; i += 2) {
    const [a, b] = [blocks[i], blocks[i + 1]];
    const prob = CONFIG.hourAggregate === "mean" ? (a.prob + b.prob) / 2 : Math.max(a.prob, b.prob);
    out.push({ start: a.start, end: b.end, prob });
  }
  return out;
}

export function downloadCsv(blocks) {
  const rows = CONFIG.exportGranularity === "hour" ? toHourly(blocks) : blocks;
  const csv = ["bloque_inicio,bloque_fin,probabilidad_cola,prediccion",
    ...rows.map((r) => `${r.start},${r.end},${r.prob.toFixed(4)},${r.prob >= CONFIG.threshold ? "HABRA_COLA" : "SIN_COLA"}`)].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  Object.assign(document.createElement("a"), { href: url, download: "vms-prediccion.csv" }).click();
  URL.revokeObjectURL(url);
}
