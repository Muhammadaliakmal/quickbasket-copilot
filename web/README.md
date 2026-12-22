# QuickBasket Customer Chat (Next.js)

Feature 7 customer web chat built with Next.js App Router. It talks only to the
QuickBasket FastAPI backend; no API keys or secrets live in this app (W8).

## Run locally

Start the backend from the `app/` folder:

```powershell
uv run uvicorn copilot.api:create_app --factory --reload --port 8000
```

Start the Next.js chat in a second terminal:

```powershell
cd web
npm.cmd install
npm.cmd run dev
```

Open http://localhost:3000. Next.js proxies `/api/...` to
`http://localhost:8000`, so the browser only calls this site's own origin.
Set `BACKEND_URL` (or `NEXT_PUBLIC_BACKEND_URL`) if the backend runs elsewhere.

## Production

```powershell
cd web
npm.cmd run build
npm.cmd start
```

Keep `FRONTEND_ORIGIN=http://localhost:3000` in the backend `.env` if a client
calls the backend directly from the browser.
