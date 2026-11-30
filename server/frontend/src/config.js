// Todos los parámetros ajustables viven aquí.
export const CONFIG = {
  repos: {
    model: "https://github.com/kamimartinez/VMS-prediction",
  },
  credits: {
    institution: "Tecnológico de Monterrey",
    year: 2026,
    authors: [
      "Jorge Garzón",
      "Kamila Martínez",
      "Sebastián Pérez",
      "Santiago Alducin",
      "Roberto Serna",
    ],
  },
  acceptedExt: [".xlsx", ".csv", ".zip", ".rar"],
  threshold: 0.5, // prob >= threshold → HABRÁ COLA
  warnThreshold: 0.4, // SIN COLA con prob >= warn → naranja
  horizonBlocks: 48, // 48 bloques de 30 min = 24 h
  blockMinutes: 30,
  hourAggregate: "max", // "max" (hay cola si algún bloque de la hora la tiene) | "mean"
  exportGranularity: "block", // "block" (48 filas) | "hour" (24 filas)
  timeoutMs: 30000,
  // Mientras no exista backend se usa el mock. Pruebas: ?mock=timeout | error | offline
  useMock: false,
  apiUrl: "/api",
};
