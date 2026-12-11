# QCA Experimental ML Laboratory UI

React + TypeScript + Vite workspace for inspecting ONNX graphs and presenting
quantization audit runs.

## Run locally

```bash
cd apps/web
npm install
npm run dev
```

## Implementation status

- React Flow canvas: interactive node movement, pan, zoom and minimap.
- Pipeline navigation: UI state only; not an execution engine.
- Metrics and logs: explicitly marked sample/placeholder data until a backend run
  supplies real measurements and events.
- API boundary: `src/lib/api.ts` describes the future FastAPI endpoints:
  `GET /api/models`, `POST /api/models/inspect`, `POST /api/jobs`,
  `GET /api/jobs/{id}`, `GET /api/runs/{id}` and
  `GET /api/jobs/{id}/events` (SSE).
- Current Python repository provides a CLI, not these HTTP endpoints. The UI does
  not claim that an audit is executing or that the sample graph is model-derived.

## Open-source components

- `@xyflow/react` (MIT): graph/workflow canvas, from
  https://github.com/xyflow/xyflow
- `motion` (MIT): UI transitions and layout animations, from
  https://github.com/motiondivision/motion
- `recharts` (MIT): chart primitives, from
  https://github.com/recharts/recharts
- Lucide React (ISC): icon set, from https://github.com/lucide-icons/lucide

A browser terminal such as xterm.js should be added only when a secure server-side
PTY or controlled command API exists. Never expose arbitrary host shell access
from the browser.
