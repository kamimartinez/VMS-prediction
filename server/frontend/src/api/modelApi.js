import { CONFIG } from "../config.js";

// Contrato esperado del backend (para cuando se conecte):
//   GET  /health  -> { status: "ok" }
//   POST /predict (multipart, campo "files") -> { blocks: [{ start:"08:00", end:"08:30", prob:0.43 }, ... x48] }

const wait = (ms, signal) =>
  new Promise((res, rej) => {
    const t = setTimeout(res, ms);
    signal?.addEventListener("abort", () => { clearTimeout(t); rej(new DOMException("Abort", "AbortError")); });
  });
const mode = () => new URLSearchParams(location.search).get("mock");
const hhmm = (m) => `${String(Math.floor(m / 60) % 24).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;

function mockBlocks() {
  const now = new Date();
  const first = Math.ceil((now.getHours() * 60 + now.getMinutes()) / 30) * 30;
  return Array.from({ length: CONFIG.horizonBlocks }, (_, i) => {
    const s = first + i * CONFIG.blockMinutes;
    const h = (s / 60) % 24;
    const peak = (c, w) => Math.exp(-((h - c) ** 2) / w);
    const p = 0.08 + 0.7 * peak(11, 2) + 0.55 * peak(18, 1.5) + 0.5 * peak(6.5, 1) + (Math.random() - 0.5) * 0.06;
    return { start: hhmm(s), end: hhmm(s + CONFIG.blockMinutes), prob: Math.min(0.99, Math.max(0.01, p)) };
  });
}

export async function getStatus() {
  if (CONFIG.useMock) { await wait(600); return mode() === "offline" ? "offline" : "ok"; }
  try { const r = await fetch(`${CONFIG.apiUrl}/health`); return r.ok ? "ok" : "offline"; } catch { return "offline"; }
}

export async function predict(files, signal) {
  if (CONFIG.useMock) {
    await wait(2200, signal);
    if (mode() === "timeout") throw Object.assign(new Error("timeout"), { code: "timeout" });
    if (mode() === "error") throw Object.assign(new Error("server"), { code: "network" });
    return { blocks: mockBlocks() };
  }
  const body = new FormData();
  files.forEach((f) => body.append("files", f));
  const r = await fetch(`${CONFIG.apiUrl}/predict`, { method: "POST", body, signal });
  if (!r.ok) throw Object.assign(new Error(`HTTP ${r.status}`), { code: "network" });
  return r.json();
}
