import { CONFIG } from "../config.js";

// Contrato del backend: POST /api/upload (multipart: model, files), seguido de
// SSE en GET /api/jobs/{id}/events para recibir notificaciones del servidor
// hasta terminar, y GET /api/jobs/{id}/results para obtener el resultado.

const wait = (ms, signal) =>
  new Promise((res, rej) => {
    const t = setTimeout(res, ms);
    signal?.addEventListener("abort", () => {
      clearTimeout(t);
      rej(new DOMException("Abort", "AbortError"));
    });
  });

const mode = () => new URLSearchParams(location.search).get("mock");
const hhmm = (m) =>
  `${String(Math.floor(m / 60) % 24).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;

function mockBlocks() {
  const now = new Date();
  const first = Math.ceil((now.getHours() * 60 + now.getMinutes()) / 30) * 30;
  return Array.from({ length: CONFIG.horizonBlocks }, (_, i) => {
    const s = first + i * CONFIG.blockMinutes;
    const h = (s / 60) % 24;
    const peak = (c, w) => Math.exp(-((h - c) ** 2) / w);
    const p =
      0.08 +
      0.7 * peak(11, 2) +
      0.55 * peak(18, 1.5) +
      0.5 * peak(6.5, 1) +
      (Math.random() - 0.5) * 0.06;
    return {
      start: hhmm(s),
      end: hhmm(s + CONFIG.blockMinutes),
      prob: Math.min(0.99, Math.max(0.01, p)),
    };
  });
}

export async function getStatus() {
  if (CONFIG.useMock) {
    await wait(600);
    return mode() === "offline" ? "offline" : "ok";
  }
  try {
    const r = await fetch(`${CONFIG.apiUrl}/health`);
    return r.ok ? "ok" : "offline";
  } catch {
    return "offline";
  }
}

async function fetchJobResult(jobId, signal) {
  const result = await fetch(`${CONFIG.apiUrl}/jobs/${jobId}/results`, { signal });
  if (!result.ok) {
    throw Object.assign(new Error(`HTTP ${result.status}`), { code: "network" });
  }
  return result.json();
}

async function pollFallback(jobId, signal, onProgress) {
  while (true) {
    const status = await fetch(`${CONFIG.apiUrl}/jobs/${jobId}`, { signal });
    if (!status.ok) {
      throw Object.assign(new Error(`HTTP ${status.status}`), { code: "network" });
    }
    const job = await status.json();
    onProgress?.(job);
    if (job.status === "failed") {
      throw Object.assign(
        new Error(job.error || "El procesamiento falló."),
        { code: "processing" },
      );
    }
    if (job.status === "completed" || job.status === "completed_with_errors") {
      return fetchJobResult(jobId, signal);
    }
    await wait(1500, signal);
  }
}

function waitForResult(jobId, signal, onProgress) {
  if (typeof EventSource === "undefined") {
    return pollFallback(jobId, signal, onProgress);
  }

  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Abort", "AbortError"));
      return;
    }

    const es = new EventSource(`${CONFIG.apiUrl}/jobs/${jobId}/events`);
    let settled = false;

    const cleanup = () => {
      es.close();
      signal?.removeEventListener("abort", onAbort);
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new DOMException("Abort", "AbortError"));
    };

    signal?.addEventListener("abort", onAbort, { once: true });

    const handleJob = async (job) => {
      onProgress?.(job);
      if (job.status === "failed") {
        settled = true;
        cleanup();
        reject(
          Object.assign(new Error(job.error || "El procesamiento falló."), {
            code: "processing",
          }),
        );
        return;
      }
      if (job.status === "completed" || job.status === "completed_with_errors") {
        settled = true;
        cleanup();
        try {
          resolve(await fetchJobResult(jobId, signal));
        } catch (err) {
          reject(err);
        }
      }
    };

    es.addEventListener("job", (event) => {
      if (settled) return;
      try {
        handleJob(JSON.parse(event.data));
      } catch (err) {
        settled = true;
        cleanup();
        reject(err);
      }
    });

    es.onerror = async () => {
      if (settled || signal?.aborted) return;
      // Si el stream se cerró o perdió conexión, verificamos el estado o caemos a polling resiliente
      if (es.readyState === EventSource.CLOSED) {
        settled = true;
        cleanup();
        try {
          resolve(await pollFallback(jobId, signal, onProgress));
        } catch (err) {
          reject(err);
        }
      }
    };
  });
}

export async function predict(files, model, signal, onProgress) {
  if (CONFIG.useMock) {
    await wait(2200, signal);
    if (mode() === "error") {
      throw Object.assign(new Error("server"), { code: "network" });
    }
    return { predictions: mockBlocks(), summary: { model } };
  }
  const body = new FormData();
  body.append("model", model);
  files.forEach((f) => body.append("files", f));
  const r = await fetch(`${CONFIG.apiUrl}/upload`, { method: "POST", body, signal });
  if (!r.ok) {
    let detail = `HTTP ${r.status}`;
    try {
      const errBody = await r.json();
      if (errBody?.detail) detail = errBody.detail;
    } catch {
      // ignore non-json error body
    }
    throw Object.assign(new Error(detail), { code: "network" });
  }
  const job = await r.json();
  onProgress?.(job);
  return waitForResult(job.id, signal, onProgress);
}
