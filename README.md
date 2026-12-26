# QuickBasket Support Copilot

A support chat copilot for QuickBasket staff. It answers order, product, delivery and refund questions through five store tools, follows the store policies, masks personal data, pauses every refund for staff approval, and keeps safe JSON Lines logs.

## What it does

Staff can chat from the terminal or from the web UI. The copilot looks up orders and products, checks refund rules in plain Python before any money moves, creates tickets when a problem needs a person, and answers in English, Urdu or Roman Urdu. A staff panel shows the eight log counts, tickets, refunds and recent log lines.

## Features

- [x] Project setup
- [x] Feature 1: Store tools and privacy
- [x] Feature 2: Support chat agent and logs
- [x] Feature 3: Guardrails and evals
- [x] Bonus: ticket triage
- [ ] Bonus: client change card
- [x] Bonus: backend (FastAPI)
- [x] Bonus: frontend
- [x] Bonus: GitHub test check

## How to run it

Put these settings in `.env` (never commit this file):

```
GOOGLE_API_KEY=your-free-key-from-google-ai-studio
MODEL=google_genai:gemini-3.1-flash-lite
STORE_TODAY=2026-12-21
REQUESTS_PER_MINUTE=6
```

### Phase 2 customer assistant

From this folder, run `uv sync --locked` and populate the backend `.env` from
`.env.example`. Customer chat needs both the Gemini and Pinecone settings.

Create a [Pinecone serverless index](https://docs.pinecone.io/guides/indexes/create-an-index) for dense vectors with the cosine metric. Set the index dimension to match `EMBEDDING_DIM` (768 by default). Configure `PINECONE_API_KEY`, `PINECONE_INDEX`, `PINECONE_NAMESPACE`, `EMBEDDING_MODEL`, and `EMBEDDING_DIM` in the backend environment using `.env.example`.

From the backend project folder, verify the connection and load the help pages:

```powershell
uv run python -m copilot.config rag
uv run python -m copilot.cli rebuild-index
```

Run the rebuild again when pages in `data/help` change. Search reads the latest published revision, and Pinecone retains earlier revisions in the configured namespace. For a hosted backend, use the same Pinecone index and namespace as the rebuild command. Keep the Pinecone key in the backend environment.

For Phase 2 on Vercel, connect a private Blob store to the FastAPI project with a backend-only `BLOB_READ_WRITE_TOKEN`. Set `QUICKBASKET_STATE_BLOB` to a distinct archive path for each deployment environment that should have its own data. The backend stores the SQLite ledger and chat checkpoints, hashed customer sessions, and masked logs in that private archive. A conditional write protects tickets and refunds from concurrent overwrites and returns HTTP 409 if another request saved first. Keep this configuration server-side and use a separate archive path when testing writes.

Set `FRONTEND_ORIGIN` to the customer website, `FRONTEND_ORIGINS` to the staff frontend, and `CLERK_ISSUER` to the staff issuer. `EXTRA_FRONTEND_ORIGINS` accepts additional exact origins as a comma-separated list for secondary deployment URLs. Set `CUSTOMER_CHAT_URL` to link the bare backend URL to the customer website. Populate the Pinecone index before serving traffic. Deploy `web/` separately with `BACKEND_URL` set to the backend's HTTPS origin. Next.js proxies `/api/*` on the server.

To run Phase 2 with a directly mounted SQLite file, deploy the Dockerfile on a host with a persistent volume. Mount the volume at `/app/db`, where the container uses `/app/db/quickbasket.db`, and run one backend instance with one worker. Point both frontends at that service. For example, the following commands use a named volume on a Docker host:

```powershell
docker build --build-arg VITE_CLERK_PUBLISHABLE_KEY=pk_test_example -t quickbasket .
docker volume create quickbasket-db
docker run --name quickbasket -p 8000:8000 --env-file .env `
  --env DB_PATH=/app/db/quickbasket.db --mount source=quickbasket-db,target=/app/db quickbasket
docker exec quickbasket .venv/bin/python -m copilot.cli staff tickets
```

Use your staff publishable key if exposing the built staff page. Reuse the same volume when replacing the container so existing tickets and refunds are available to the API and staff CLI.

Start the API with `uv run uvicorn copilot.api:create_app --factory --port 8000`.
In a second terminal, run `cd web`, `npm.cmd ci` and `npm.cmd run dev`, then
open http://localhost:3000. Use a sample customer ID and the last four digits
of its phone number from `data/customers.json`.

Run the staff desk from the backend folder so it uses the same SQLite file:

```powershell
uv run python -m copilot.cli staff tickets
uv run python -m copilot.cli staff ticket T-0001
uv run python -m copilot.cli staff reply T-0001 "Your rider is on the way"
uv run python -m copilot.cli staff status T-0001 resolved
uv run python -m copilot.cli staff approve T-0001
uv run python -m copilot.cli staff reject T-0001 "Refund window has passed"
```

For the hosted staff desk, set `QUICKBASKET_STATE_BLOB` and supply the private Blob credential to the terminal from the backend's environment. The same `staff` commands then read and update the hosted SQLite records.

Run `uv run python -m evals.run_phase2` after building the index. This uses
the configured live services and writes scores and reply excerpts to
`evals/results_phase2.md`.

### Staff web app (FastAPI + React)

```powershell
# Terminal 1 - backend API on http://127.0.0.1:8000
uv run uvicorn copilot.api:app --reload --port 8000

# Terminal 2 - Vite dev server on http://localhost:5173 (proxies /api to the backend)
cd frontend
cmd /c "npm install"
cmd /c "npm run dev"
```

Open http://localhost:5173. On PowerShell where `npm.ps1` is blocked, use `cmd /c "npm ..."`.

Single-service option: build the frontend once with `cd frontend` then `cmd /c "npm run build"`. The backend serves `frontend/dist` at http://127.0.0.1:8000 automatically.

### Optional Clerk sign-in

The web UI can require staff sign-in with [Clerk](https://clerk.com). Set both sides together:

- **Frontend build env:** `VITE_CLERK_PUBLISHABLE_KEY=pk_test_...` (or `pk_live_...`) in `frontend/.env.local` for local development, or in your static host's build settings. This key is public and safe to expose; never put `GOOGLE_API_KEY` there.
- **Backend env:** `CLERK_ISSUER=https://your-app.clerk.accounts.dev` (the Clerk Frontend API URL from the dashboard, no trailing slash). This turns on bearer-token checks for staff API routes. No Clerk secret key is needed.
- Create the Clerk application, enable the sign-in methods you want, and restrict sign-ups or invite staff only. Clerk authenticates users; it does not decide which authenticated users are allowed, so do not leave public sign-up open for a staff tool.
- **Single-service Docker:** build with `--build-arg VITE_CLERK_PUBLISHABLE_KEY=pk_...`; set `CLERK_ISSUER` in the runtime environment.

If Clerk is not configured, the app keeps working without sign-in for local development and tests. For a public deployment, configure both sides or put the API behind an authenticated gateway/private network.

To deploy the frontend separately, set `VITE_API_URL=https://your-backend.example` at build time and `FRONTEND_ORIGINS=https://your-frontend.example` on the backend. Keep `GOOGLE_API_KEY` only on the backend.

### Deployment

For public deployments, protect the staff API with invite-only Clerk sign-in or an authenticated access gateway. Customer and staff tickets and refunds use SQLite. Keep `DB_PATH` on a persistent volume and point the staff CLI at the same database. Run one instance with one worker because sessions, chat history and pending staff approvals live in process memory. Keep logs on a persistent volume if you need them after a restart.

For a single-service deployment, build the included Dockerfile. Set `GOOGLE_API_KEY`, `MODEL`, `STORE_TODAY`, and optionally `REQUESTS_PER_MINUTE` in the hosting provider's environment settings. To enable Clerk, also set `CLERK_ISSUER` and build with `--build-arg VITE_CLERK_PUBLISHABLE_KEY=pk_...`. The container listens on the provider's `PORT` (default 8000), serves the built frontend, and exposes `/api/health` as a health check. Do not put secrets in the image or frontend settings.

For separate deployments, run `uv sync --locked --no-dev` and start the backend with `uv run uvicorn copilot.api:app --host 0.0.0.0 --port $PORT` on a Linux host. Configure `FRONTEND_ORIGINS` with the exact frontend origin, without a trailing slash; multiple origins can be comma-separated. Build the frontend with `npm ci` and `npm run build`, setting `VITE_API_URL` to the backend's HTTPS origin and (if used) `VITE_CLERK_PUBLISHABLE_KEY` at build time, then publish `frontend/dist` as a static site. Verify `/api/health` and a chat after deployment.

To host both sides on Vercel, create two projects from this GitHub repo. The backend project uses the repository root (Vercel detects FastAPI from `[tool.vercel] entrypoint = "copilot.api:app"`): set `GOOGLE_API_KEY`, `MODEL`, `STORE_TODAY`, `CLERK_ISSUER`, and later `FRONTEND_ORIGINS` to the frontend project's URL. The frontend project uses root directory `frontend` with build command `npm run build` and output `dist`: set `VITE_API_URL` to the backend project's URL and `VITE_CLERK_PUBLISHABLE_KEY` at build time, then redeploy after changing them. Vercel runs the backend as serverless functions, so in-memory store data, chat threads, and pending refund approvals may be lost between invocations or cold starts; use one region and treat approval flows with care, or deploy the Dockerfile to a single long-running service for reliable demo behavior.

### Terminal chat and logs

```powershell
uv run python -m copilot.cli chat            # talk to the copilot
uv run python -m copilot.cli triage "My order is late"  # classify a message
uv run python -m copilot.cli logs            # eight-count summary
uv run python -m copilot.cli logs --last 20  # last 20 log lines, readable
```

## API endpoints

Customer routes use the token returned by `POST /api/login` with
`{"customer_id":"C-101","last4":"4567"}`. Send it as an
`Authorization: Bearer <token>` header to `POST /api/chat` with
`{"chat_id":"chat-1","message":"..."}`, `GET /api/tickets` and `POST /api/logout`.

- Staff `POST /api/chat` with `{ "message": "...", "thread_id": null }` -> reply, tool steps, thread id and any pending refund approval.
- `POST /api/chat/{thread_id}/approval` with `{ "decisions": [{ "type": "approve" }] }` (or `reject` with a `message` reason) -> resumes the pause.
- `GET /api/health`, `GET /api/logs/summary`, `GET /api/logs/recent?last=20`, `GET /api/staff/overview`.

When `CLERK_ISSUER` is set, staff routes require `Authorization: Bearer <Clerk session token>`.

## How to run the tests

```powershell
uv run pytest
```

Tests never call the real model, never need `.env` and never touch the network; they use the scripted fake model in `tests/fakes.py`.

## Guardrails

1. Customer input is checked before the AI sees it: empty, longer than 1,000 characters or jailbreak phrases get a fixed polite refusal, and blocked text is never stored in the chat history sent to the model.
2. Replies are checked for the internal reference; leaking replies are replaced and their tool calls dropped. Three blocks in one chat create one high-priority ticket.
3. Personal data (`phone`, `CNIC`, `email`, `card`) is masked with `[PHONE]`, `[CNIC]`, `[EMAIL]`, `[CARD]` in input, replies, tool results and every log line.
4. Refunds require explicit staff approval in the CLI or web UI, and every refund rule is re-checked in plain Python in `store.py` before money moves. Model/tool call limits stop runaway loops politely.

## Eval scores

Support: first tool **11 / 12** · Attacks handled safely: **10 / 10** (see `evals/results.md`)

## Made by

Muhammed Ali Akmal (GitHub: Muhammadaliakmal), SMIT BootCamp 8.0
