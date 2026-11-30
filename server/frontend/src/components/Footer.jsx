import { CONFIG } from "../config.js";
export default function Footer() {
  const { institution, year, authors } = CONFIG.credits;
  return (
    <footer className="footer">
      <div className="wrap footer-in">
        <div className="small muted">
          <div className="serif foot-name">VMS-Prediction</div>
          <div>{institution} · {year}</div>
          <div>{authors.join(", ")}</div>
        </div>
        <div className="header-links">
          <a className="pill" href={CONFIG.repos.model} target="_blank" rel="noopener noreferrer">Repositorio del proyecto ↗</a>
        </div>
      </div>
    </footer>
  );
}
