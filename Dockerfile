FROM node:22-alpine AS frontend
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
# Optional Clerk sign-in: this publishable key is public and is baked into the
# static bundle only when supplied at build time. Never pass a secret here.
ARG VITE_CLERK_PUBLISHABLE_KEY=
RUN VITE_CLERK_PUBLISHABLE_KEY="$VITE_CLERK_PUBLISHABLE_KEY" npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DB_PATH=/app/db/quickbasket.db
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY copilot/ ./copilot/
COPY data/ ./data/
COPY --from=frontend /app/frontend/dist ./frontend/dist
VOLUME ["/app/db"]
EXPOSE 8000
CMD ["sh", "-c", "exec .venv/bin/uvicorn copilot.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
