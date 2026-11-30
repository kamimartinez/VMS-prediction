# VMS-Prediction (frontend)

React + Vite. Sin backend: usa un mock en `src/api/modelApi.js`.

    npm install
    npm run dev

Probar estados de error: `?mock=timeout`, `?mock=error`, `?mock=offline`.

## Conectar el backend
1. En `src/config.js`: `useMock: false`, `apiUrl` y las URLs de `repos`.
2. Contrato esperado:
   - `GET /health` → 200 si el modelo está activo.
   - `POST /predict` (multipart, campo `files`) → `{ "blocks": [{ "start": "08:00", "end": "08:30", "prob": 0.43 }, ...] }` (48 bloques).

## Parámetros en `src/config.js`
`threshold` (0.5), `warnThreshold` (0.4), `hourAggregate` ("max" | "mean"), `exportGranularity` ("block" | "hour"), `timeoutMs`.

## Notas
- `.zip` se inspecciona en el navegador (debe contener al menos un `.csv`). `.rar` no se puede abrir en el navegador: su contenido debe validarlo el backend.
