import { useEffect, useRef, useState } from "react";
import { getStatus, predict } from "./api/modelApi.js";
import Header from "./components/Header.jsx";
import Uploader from "./components/Uploader.jsx";
import Results from "./components/Results.jsx";
import Footer from "./components/Footer.jsx";

export default function App() {
  const [service, setService] = useState("checking"); // checking | ok | offline
  const [files, setFiles] = useState([]); // [{id, file}]
  const [model, setModel] = useState("logistic_regression");
  const [phase, setPhase] = useState("idle"); // idle | loading | done
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [alerts, setAlerts] = useState([]); // [{id, kind:"error"|"warn", text, retry?}]
  const abortRef = useRef(null);
  const resultsRef = useRef(null);

  useEffect(() => {
    getStatus().then(setService);
  }, []);

  const pushAlert = (text, kind = "error", retry = false) =>
    setAlerts((a) => [...a, { id: crypto.randomUUID(), kind, text, retry }]);
  const dismiss = (id) => setAlerts((a) => a.filter((x) => x.id !== id));

  const addFiles = ({ valid, errors }) => {
    setFiles((f) => [...f, ...valid]);
    errors.forEach((t) => pushAlert(t));
  };
  const removeFile = (id) => setFiles((f) => f.filter((x) => x.id !== id));
  const reset = () => {
    abortRef.current?.abort("cancelled");
    setFiles([]);
    setAlerts([]);
    setResult(null);
    setProgress(0);
    setPhase("idle");
  };

  const cancel = () => {
    abortRef.current?.abort("cancelled");
  };

  const run = async () => {
    setAlerts([]);
    setProgress(0);
    setPhase("loading");
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      const data = await predict(
        files.map((f) => f.file),
        model,
        ctrl.signal,
        (job) => {
          if (typeof job?.progress === "number") {
            setProgress(job.progress);
          }
        },
      );
      setResult(data);
      setPhase("done");
      setTimeout(
        () =>
          resultsRef.current?.scrollIntoView({
            behavior: "smooth",
            block: "start",
          }),
        50,
      );
    } catch (e) {
      setPhase(result ? "done" : "idle");
      if (e.name === "AbortError" || ctrl.signal.aborted) {
        pushAlert("Análisis cancelado.", "warn", false);
      } else {
        pushAlert(e.message || "No se pudo procesar la solicitud.", "error", true);
      }
    } finally {
      abortRef.current = null;
    }
  };

  return (
    <div className="page">
      <Header service={service} />
      <main className="wrap">
        <section className="intro">
          <h1 className="serif">
            ¿Habrá cola en el robot durante las próximas 24 horas?
          </h1>
          <p className="muted">
            Sube los registros del robot y obtén una predicción por bloque
            horario.
          </p>
        </section>
        <Uploader
          files={files}
          model={model}
          alerts={alerts}
          loading={phase === "loading"}
          progress={progress}
          offline={service === "offline"}
          onModelChange={setModel}
          onAdd={addFiles}
          onRemove={removeFile}
          onClear={reset}
          onDismiss={dismiss}
          onPredict={run}
          onCancel={cancel}
        />
        {phase !== "idle" || result ? (
          <div ref={resultsRef}>{result && <Results result={result} />}</div>
        ) : null}
      </main>
      <Footer />
    </div>
  );
}
