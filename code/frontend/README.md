# Reachy Classroom Assistant — Frontend

Vite + React + TypeScript control UI for the Reachy classroom assistant backend.

## Development

```bash
npm install
npm run dev
```

The dev server listens on port `5173` and proxies `/api` to `http://localhost:8100` and `/ws` to `ws://localhost:8100`.

## Scripts

- `npm run dev` — start Vite dev server
- `npm run lint` — run ESLint
- `npm test` — run Vitest suite
- `npm run build` — type-check (`tsc -b`) and build production bundle
