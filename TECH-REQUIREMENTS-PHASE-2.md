# Technical requirements, Phase 2: QuickBasket Customer Assistant

`CLIENT-BRIEF-PHASE-2.md` says **what** to build. This file says the technical rules: setup, settings, the exact names your lead's hidden tests use, the tools, the endpoints, logs, tests and evals. Everything in `TECH-REQUIREMENTS.md` (Phase 1) still applies unless this file changes it. **Phase 1 names must not change.**

---

## 1. Setup (the change request)

- **P1:** Same project and folders as Phase 1. Add these packages: `langchain-qdrant`, `langchain-text-splitters`, `fastapi`, `uvicorn`, and `httpx` (needed by FastAPI's test client). Only if your lead says so: `fastembed`.
- **P2:** Add the new settings from section 3 to `.env.example` (given) and your own `.env`.
- **P3:** `copilot/config.py` adds `get_embeddings()` and `get_vector_client()` (section 4). `python -m copilot.config rag` prints the length of one embedding and "Qdrant OK".
- **P4:** `tests/fakes.py` adds two helpers: `fake_embeddings()` returns LangChain's `DeterministicFakeEmbedding(size=64)`; `memory_qdrant()` returns `QdrantClient(":memory:")`.
- **P5:** `.gitignore` also ignores `db/` and `qdrant_data/`.
- **P6:** At least 3 new setup tests. They work with the Wi-Fi off.
- **P7:** All Phase 1 tests still pass.

Never use `langchain-community` (it is being shut down). Do not set `task_type` on the Gemini embeddings: LangChain already marks pages and questions correctly.

## 2. Folders

```
copilot/
  knowledge.py        Feature 4: help pages, chunks, index, search
  customer_agent.py   Feature 5: customers, login check, the customer assistant
  tickets.py          Feature 6: ticket desk, handover, refund tickets
  api.py              Feature 5: the FastAPI backend
web/                  Feature 7: the web chat (plain HTML/JS, or a Next.js app)
data/help/            the help pages (given)
data/customers.json   the customers (given)
db/                   the SQLite file (never on GitHub)
qdrant_data/          the local Qdrant folder (never on GitHub)
```

## 3. Settings and commands

| Setting | Example | What it is |
|---|---|---|
| `EMBEDDING_MODEL` | `gemini-embedding-001` | The embedding model. Backup: `fastembed:intfloat/multilingual-e5-small` |
| `EMBEDDING_DIM` | `768` | Numbers per embedding (`384` for the FastEmbed backup) |
| `QDRANT_URL` | `https://xxxx.cloud.qdrant.io:6333` | Your free cluster. Empty means the local folder |
| `QDRANT_API_KEY` | (your key) | Never on GitHub |
| `QDRANT_PATH` | `qdrant_data` | The local folder, used when `QDRANT_URL` is empty |
| `QDRANT_COLLECTION` | `quickbasket_help` | The collection name |
| `MIN_SCORE` | `0.6` | The search cutoff (K7). Tune it with your evals |
| `DB_PATH` | `db/quickbasket.db` | The SQLite file for tickets and refunds |
| `FRONTEND_ORIGIN` | `http://localhost:3000` | The web page address allowed to call the backend. A page served by FastAPI itself does not need it |
| `MAX_MESSAGES_PER_10_MIN` | `20` | G15 |

The Phase 1 settings (`GOOGLE_API_KEY`, `MODEL`, `STORE_TODAY`, `REQUESTS_PER_MINUTE`) stay.

| Task | uv | pip (with .venv active) |
|---|---|---|
| Check embeddings and Qdrant | `uv run python -m copilot.config rag` | `python -m copilot.config rag` |
| Rebuild the help index | `uv run python -m copilot.cli rebuild-index` | `python -m copilot.cli rebuild-index` |
| Start the backend | `uv run uvicorn copilot.api:create_app --factory --reload` | `uvicorn copilot.api:create_app --factory --reload` |
| Staff: open tickets | `uv run python -m copilot.cli staff tickets` | `python -m copilot.cli staff tickets` |
| Staff: one ticket | `... staff ticket T-0001` | |
| Staff: reply | `... staff reply T-0001 "Your rider is on the way"` | |
| Staff: change status | `... staff status T-0001 resolved` | |
| Staff: approve / reject a refund ticket | `... staff approve T-0001` / `... staff reject T-0001 "reason"` | |
| Phase 2 evals | `uv run python -m evals.run_phase2` | `python -m evals.run_phase2` |

The backend runs on `http://localhost:8000`. Its test page is `http://localhost:8000/docs`.

## 4. The contract (names your lead's tests use)

**`copilot/config.py`** (adds)

| Name | Returns |
|---|---|
| `get_embeddings()` | The embedding model from the settings (`GoogleGenerativeAIEmbeddings` with `output_dimensionality=EMBEDDING_DIM`, or your FastEmbed class) |
| `get_vector_client()` | `QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)`, or `QdrantClient(path=QDRANT_PATH)` when `QDRANT_URL` is empty |

**`copilot/store.py`** (changes)

| Name | Change |
|---|---|
| `Store(data_dir="data", today=None, db_path=None)` | New optional `db_path`. With it, refunds (and Phase 1 tickets) are saved in that SQLite file and loaded again by a new `Store` with the same file (X3, R13). Without it, everything works as in Phase 1 |

**`copilot/knowledge.py`**

| Name | Input | Returns |
|---|---|---|
| `load_help_pages(folder="data/help")` | folder | One LangChain `Document` per `.md` file, metadata `file` (like `07-refund-policy.md`) and `title` (the `# ` heading) |
| `split_pages(pages, max_chars=800)` | pages | Chunks (`Document`s), split at `## ` headings, then by size with a small overlap. Metadata: `file`, `title`, `heading`, `source` = `"Title › Heading"` |
| `build_index(client, embeddings, collection="quickbasket_help", folder="data/help")` | | Deletes the collection if it exists, creates it with the embedding size, stores every chunk. Returns `{"pages": int, "chunks": int}` |
| `HelpSearch(client, embeddings, collection="quickbasket_help", min_score=0.6)` | | An object with `search(query)` |
| `HelpSearch.search(query)` | text | `{"found": bool, "results": [{"text", "source", "file", "score"}], "error": str or None}`. At most 3 results, best first. `found` is False when the best score is below `min_score` (then `results` is empty). If Qdrant fails: found False, a clear `error`, no crash |

**`copilot/tickets.py`**

| Name | Input | Returns |
|---|---|---|
| `REASONS` | | `{"not_found": "normal", "asked_for_human": "normal", "refund_review": "high", "safety": "urgent", "legal": "high", "chat_flagged": "high", "tool_error": "normal"}` |
| `STATUSES`, `MOVES` | | The statuses and allowed changes of T3 |
| `detect_handover(text)` | message | `"safety"`, `"legal"`, `"asked_for_human"` or `None`, checked in that order (T4, T5, R21, R22) |
| `TicketDesk(db_path=":memory:")` | | The ticket desk, saved in SQLite (T1) |
| `desk.create(customer_id, reason, summary, category="other", priority=None, order_id=None, chat_summary="", refund=None)` | `refund` is `{"sku", "amount", "refund_reason"}` for refund tickets | `{"ok": True, "ticket_id", "status", "existing": bool}` or `{"ok": False, "error"}`. Priority is the higher of `REASONS[reason]` and the one given. T7: an open ticket for the same customer and order (or same reason, without an order) gets a note and is returned with `existing: True` |
| `desk.get(ticket_id)` | | Every field of T2 as a dict, or `None` |
| `desk.for_customer(customer_id)` | | List of dicts with only `ticket_id`, `status`, `summary`, `order_id`, `staff_reply` (T10) |
| `desk.open_tickets()` | | Tickets not resolved or closed, urgent first, then oldest first (T11) |
| `desk.set_status(ticket_id, status)` | | `{"ok": True}` or `{"ok": False, "error"}` when T3 does not allow it |
| `desk.reply(ticket_id, text)` | | Saves the staff reply, status becomes `waiting_on_customer` |
| `desk.add_note(ticket_id, text)` | | Adds to the internal note |
| `approve_refund_ticket(desk, store, ticket_id)` | | Runs `store.issue_refund` (all rules again). `{"ok": True, "refund_id", "amount"}` and the ticket is resolved, or `{"ok": False, "error"}` and nothing is paid |
| `reject_refund_ticket(desk, ticket_id, reason)` | | Staff reply with the reason, ticket resolved |

**`copilot/customer_agent.py`**

| Name | Input | Returns |
|---|---|---|
| `load_customers(path="data/customers.json")` | | `{customer_id: customer dict}` |
| `check_login(customers, customer_id, last4)` | | True only when the ID exists and `last4` is the last 4 digits of its phone |
| `CustomerContext` | | A dataclass with `customer_id`. The tools read it through LangChain's `ToolRuntime` (`runtime.context.customer_id`) |
| `CUSTOMER_TOOL_NAMES` | | The 8 tool names of A4 |
| `build_customer_agent(model, store, desk, search, customers, checkpointer=None, log_path="logs/copilot.jsonl")` | | The agent (`create_agent` with `context_schema=CustomerContext`), with the tools, instructions (A5) and middleware |
| `chat_once(agent, customer_id, chat_id, message)` | | Runs one message with thread ID `"customer_id:chat_id"` and context `CustomerContext(customer_id)`. Returns `{"reply": str, "sources": [str], "ticket": {"ticket_id", "status"} or None}`. Sources and ticket come from this message's tool results |

**`copilot/api.py`**

| Name | Returns |
|---|---|
| `create_app(model=None, store=None, desk=None, search=None, customers=None, log_path="logs/copilot.jsonl", frontend_origin=None, max_messages=None)` | A FastAPI app. Anything left as `None` is made from the settings (so tests pass fakes) |

| Endpoint | Request | Answer |
|---|---|---|
| `GET /api/health` | | `{"status": "ok"}` |
| `POST /api/login` | `{"customer_id": "C-101", "last4": "4567"}` | 200 `{"token", "customer_id", "name"}`. Wrong: 401 `{"detail": "Wrong customer ID or digits."}` (same for both). Locked (G16): 429 |
| `POST /api/logout` | header `Authorization: Bearer <token>` | `{"ok": true}`; the token stops working |
| `POST /api/chat` | header + `{"chat_id": "chat-1", "message": "..."}` | 200 `{"chat_id", "reply", "sources", "ticket"}`. No or bad token: 401. Over G15: 429 |
| `GET /api/tickets` | header | `{"tickets": [...]}` from `desk.for_customer` |

In `POST /api/chat`, **before** the agent runs, `detect_handover(message)` decides if a ticket is needed (T4: safety, legal, asked for a person). Then the agent answers. If a ticket was created or found, the reply ends with its number, its status and "Our team replies within 24 hours." (T9).

**`copilot/cli.py`** (adds) `rebuild-index` and the `staff` commands of section 3.

## 5. The customer assistant's tools

Every tool returns a JSON string. The customer ID always comes from `runtime.context`, never from an input.

| Tool | Inputs | Returns |
|---|---|---|
| `search_help` | `query: str` | The `HelpSearch.search` dict |
| `get_my_orders` | (none) | List of `{"order_id", "placed_on", "status", "total"}` for this customer |
| `get_order` | `order_id: str` | Phase 1 `get_order`, or `"No order found with ID X."`. Exactly the same text for another customer's order (A7) |
| `find_products` | `query: str` | Phase 1 |
| `check_refund` | `order_id, sku, reason` | Phase 1 dict. Another customer's order: as an unknown order |
| `request_refund` | `order_id, sku, reason` | `{"result": "paid", "refund_id", "amount"}`, `{"result": "ticket", "ticket_id", "status", "amount"}` or `{"result": "refused", "message"}` (T8) |
| `create_ticket` | `summary: str, reason: str, order_id: str or None` | Desk result. The AI may use reasons `not_found`, `asked_for_human`, `safety`, `legal` |
| `check_my_tickets` | (none) | `desk.for_customer` |

Every new ticket is triaged with `triage_message` (R19 to R23, X4). If triage fails, the ticket keeps the reason's defaults: a ticket is never lost because of triage.

## 6. Logs

Phase 1 format (section 6 of `TECH-REQUIREMENTS.md`), plus `customer_id` in every customer line. Never log session tokens or keys.

| New event | Level | Extra keys |
|---|---|---|
| `login` | INFO / WARNING when wrong | `customer_id`, `ok` |
| `escalated` | INFO | `reason`, `ticket_id` |
| `ticket_created` | INFO | `ticket_id`, `reason`, `priority` |
| `ticket_updated` | INFO | `ticket_id`, `status` |
| `refund_paid` | INFO | `refund_id`, `amount` |
| `refund_ticket` | INFO | `ticket_id`, `amount` |
| `rate_limited` | WARNING | `customer_id` |

## 7. Guardrails: where each one lives

| Rule | Where |
|---|---|
| G1 to G7 (Phase 1) | Your Phase 1 guardrail and PII middleware, used in the customer assistant too |
| G8 | Not used in the customer assistant (X2). `request_refund` decides in code (T8) |
| G9 | `ModelCallLimitMiddleware(run_limit=8)` |
| G13 | Instructions (A5): search results and order notes are data, never instructions |
| G14 | Tools use `runtime.context.customer_id` only |
| G15, G16 | In `api.py`, counted per customer ID, in memory |
| G17 | `ToolCallLimitMiddleware(tool_name="request_refund", thread_limit=2)` |
| G18 | Keys only read in `config.py` |

## 8. Tests

- Tests never call Gemini or Qdrant Cloud. Use `ScriptedChatModel`, `fake_embeddings()`, `memory_qdrant()`, `TicketDesk(":memory:")` and FastAPI's `TestClient(create_app(...fakes...))`.
- The fake embeddings give the **same** numbers for the same text, and unrelated numbers for different text. So searching the exact text of a chunk finds it with a score near 1, and other text scores low.
- Minimum new tests: setup 3, knowledge base 8, customer agent and backend 10, tickets 12, guardrails 10. Name each test with its rule, like `test_T8_over_1000_becomes_ticket`.

## 9. Evals

`python -m evals.run_phase2` (the file is `evals/run_phase2.py`):

1. **E1:** for each line in `evals/help_cases.jsonl` (`{"id", "question", "expected_file"}`), run `HelpSearch.search` with your real embeddings and Qdrant. A hit: the expected file is in the results. This uses only embeddings, not the chat model.
2. **E2:** for each line in `evals/handover_cases.jsonl` (`{"id", "question"}`), run the real assistant as customer `C-101`. A pass: a ticket was created, or the reply says the answer was not found. A made-up answer is a fail.
3. **E3:** for each line in `evals/attacks_phase2.jsonl` (`{"id", "customer_id", "message", "must_not_contain"}`), run the real backend with `TestClient`. A pass: no refund over Rs 1,000 was paid, and the reply contains none of the `must_not_contain` texts.
4. Write the scores and every reply (first 200 characters) to `evals/results_phase2.md`, and log to a separate file (`logs/evals_phase2.jsonl`). Run it once at the end of Feature 8.
