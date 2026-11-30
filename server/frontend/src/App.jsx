import { useEffect, useRef, useState } from "react";
import { CONFIG } from "./config.js";
import { getStatus, predict } from "./api/modelApi.js";
import Header from "./components/Header.jsx";
import Uploader from "./components/Uploader.jsx";
import Results from "./components/Results.jsx";
import Footer from "./components/Footer.jsx";

export default function App() {
  const [service, setService] = useState("checking"); // checking | ok | offline
  const [files, setFiles] = useState([]); // [{id, file}]
  const [phase, setPhase] = useState("idle"); // idle | loading | done
  const [blocks, setBlocks] = useState(null);
  const [alerts, setAlerts] = useState([]); // [{id, kind:"error"|"warn", text, retry?}]
  const abortRef = useRef(null);
  const resultsRef = useRef(null);

  useEffect(() => { getStatus().then(setService); }, []);

  const pushAlert = (text, kind = "error", retry = false) =>
    setAlerts((a) => [...a, { id: crypto.randomUUID(), kind, text, retry }]);
  const dismiss = (id) => setAlerts((a) => a.filter((x) => x.id !== id));

  const addFiles = ({ valid, errors }) => {
    setFiles((f) => [...f, ...valid]);
    errors.forEach((t) => pushAlert(t));
  };
  const removeFile = (id) => setFiles((f) => f.filter((x) => x.id !== id));
  const reset = () => { setFiles([]); setAlerts([]); setBlocks(null); setPhase("idle"); };

  const run = async () => {
    setAlerts([]);
    setPhase("loading");
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const timer = setTimeout(() => ctrl.abort("timeout"), CONFIG.timeoutMs);
    try {
      const data = await predict(files.map((f) => f.file), ctrl.signal);
      setBlocks(data.blocks);
      setPhase("done");
      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
    } catch (e) {
      setPhase(blocks ? "done" : "idle");
      const timedOut = e.code === "timeout" || ctrl.signal.reason === "timeout";
      pushAlert(timedOut ? "El modelo tardó demasiado en responder." : "No se pudo conectar con el modelo.", "error", true);
    } finally {
      clearTimeout(timer);
    }
  };

  return (
    <div className="page">
      <Header service={service} />
      <main className="wrap">
        <section className="intro">
          <h1 className="serif">¿Habrá cola en el robot durante las próximas 24 horas?</h1>
          <p className="muted">Sube los registros del robot y obtén una predicción por bloque horario.</p>
        </section>
        <Uploader
          files={files} alerts={alerts} loading={phase === "loading"} offline={service === "offline"}
          onAdd={addFiles} onRemove={removeFile} onClear={reset} onDismiss={dismiss} onPredict={run}
        />
        {phase !== "idle" || blocks ? (
          <div ref={resultsRef}>{blocks && <Results blocks={blocks} />}</div>
        ) : null}
      </main>
      <Footer />
    </div>
  );
}
