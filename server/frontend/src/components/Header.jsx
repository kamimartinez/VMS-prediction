const TEXT = { checking: "Conectando…", ok: "Modelo activo", offline: "Modelo desconectado" };
const COLOR = { checking: "var(--amber)", ok: "var(--forest)", offline: "var(--terracotta)" };

export default function Header({ service }) {
  return (
    <header className="wrap header">
      <div className="brand">
        <span className="logo" aria-hidden="true" />
        <div>
          <div className="serif brand-name">VMS-Prediction</div>
          <div className="muted small">Predicción de cola en robot de ordeño</div>
        </div>
      </div>
      <nav className="header-links" aria-label="Enlaces del proyecto">
        <span className="pill" role="status"><span className="dot" style={{ background: COLOR[service] }} />{TEXT[service]}</span>
      </nav>
    </header>
  );
}
