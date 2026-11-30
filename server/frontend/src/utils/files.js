import JSZip from "jszip";
import { CONFIG } from "../config.js";

export const formatSize = (b) => (b < 1024 ? `${b} B` : b < 1048576 ? `${Math.round(b / 1024)} KB` : `${(b / 1048576).toFixed(1)} MB`);
const ext = (n) => n.slice(n.lastIndexOf(".")).toLowerCase();

/** Valida archivos nuevos. Devuelve { valid: [{id,file}], errors: [string] } */
export async function validateFiles(list, existing = []) {
  const valid = [], errors = [];
  const dup = (a, b) => a.file.name === b.name && a.file.size === b.size;
  for (const file of list) {
    const e = ext(file.name);
    if (!CONFIG.acceptedExt.includes(e)) { errors.push(`${file.name}: formato no soportado. Solo se aceptan .csv, .zip y .rar.`); continue; }
    if (existing.some((x) => dup(x, file)) || valid.some((x) => dup(x, file))) { errors.push(`${file.name} ya está en la lista.`); continue; }
    if (file.size === 0) { errors.push(`${file.name} está vacío.`); continue; }
    if (e === ".zip") {
      try {
        const zip = await JSZip.loadAsync(file);
        const csvs = Object.values(zip.files).filter((f) => !f.dir && ext(f.name) === ".csv");
        if (!csvs.length) { errors.push(`${file.name} no contiene archivos .csv válidos.`); continue; }
      } catch { errors.push(`${file.name} parece estar dañado y no se pudo abrir.`); continue; }
    }
    // .rar no se puede inspeccionar en el navegador: su contenido lo validará el backend.
    valid.push({ id: crypto.randomUUID(), file });
  }
  return { valid, errors };
}
