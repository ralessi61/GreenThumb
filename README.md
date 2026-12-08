# GreenThumb Marketplace — AI Customer Support Assistant

Conversational ReAct AI assistant for **GreenThumb Marketplace**, an e-commerce store specialized in gardening supplies (seeds, bulbs, tools, pots, soils, and fertilizers). Built with **LangChain**, **LiteLLM**, **ChromaDB**, **Pydantic**, **FastAPI**, **RAGAS**, and **DeepEval**.

### Features
- **Seasonal Agronomic Advice & Product Q&A**: technical support on catalog items and cultivation guides via RAG over 32 Markdown documents.
- **Order Tracking, Shipping, Returns & Refunds**: real-time order lookup (`orders.json`) combined with company shipping and return policies.
- **Automatic Human Escalation**: seamless handoff to a human Customer Care operator for critical issues, high-value claims, or out-of-scope requests.
- **Production-Ready Architecture**: FastAPI local deployment, explicit STM/LTM memory, Pydantic-validated JSON structured output, and quantitative evaluation with RAGAS and DeepEval.

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/ralessi61/GreenThumb.git
   cd GreenThumb
   ```

2. Create and activate a virtual environment, then install the pinned dependencies from `requirements.txt`:
   ```bash
   python -m venv venv
   # Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # Linux / macOS:
   source venv/bin/activate

   pip install -r requirements.txt
   ```

3. Configure environment variables by copying `.env.example` to `.env` and setting your `OPENAI_API_KEY`:
   ```bash
   cp .env.example .env
   ```

### Running the API Locally (FastAPI)

Start the local FastAPI server with Uvicorn:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH="src"; uvicorn greenthumb.api:app --host 127.0.0.1 --port 8000 --reload
```

```bash
# Linux / macOS
PYTHONPATH=src uvicorn greenthumb.api:app --host 127.0.0.1 --port 8000 --reload
```

Once running, interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

#### Example API Calls

Check service health and indexed ChromaDB chunks:
```bash
curl http://127.0.0.1:8000/health
```

Send a composite multi-tool question to `POST /chat`:
```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Quando arriva l'\''ordine 1042? Posso piantare adesso i bulbi di tulipano?"}'
```

Example JSON response:
```json
{
  "session_id": "597d283d",
  "answer": "L'ordine 1042 è stato spedito e la consegna è prevista per domani tramite BRT Espresso. I bulbi di tulipano vanno piantati in autunno (ottobre-novembre): conservali in un luogo fresco e asciutto fino al momento della piantumazione.",
  "confidence": "high",
  "sources": ["guides/bulbi_autunnali.md"],
  "needs_human": false
}
```

Retrieve the conversation history for a session:
```bash
curl http://127.0.0.1:8000/history/597d283d
```

### Running Quantitative Evaluation (RAGAS + DeepEval)

Run the 15-case evaluation suite (`src/data/eval_dataset.json`) measuring **RAGAS** (`Faithfulness`, `ResponseRelevancy`, `LLMContextRecall`), **DeepEval** (`AnswerRelevancyMetric`), and deterministic **Escalation Accuracy**:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH="src"; python -W ignore -m greenthumb.evaluation
```

### Running Tests

The `tests/` directory contains the `pytest` suite (24 tests) covering Pydantic validation, Short-Term Memory trimming, the LangChain tools, end-to-end ReAct agent orchestration, and the FastAPI endpoints:

- `tests/conftest.py`: configures `src/` on `sys.path` and shared fixtures (`session_manager`).
- `tests/test_models.py`: validates `ChatRequest` (default `user_id="guest"`, whitespace stripping, truncation, blank rejection) and `AgentResponse` (`confidence="low"` enforcing `needs_human=True`).
- `tests/test_memory.py`: verifies `SessionManager` lifecycle, token-based `trim_messages` budget compliance (`start_on="human"`), and JSON serialization.
- `tests/test_tools.py`: verifies `sanitize_input`, `get_order_status` (`1042`, `#1042` with SQL injection payload, missing `9999`), `search_catalog_kb` (in-domain source tracking and out-of-scope threshold filtering), and `escalate_to_human`.
- `tests/test_agent.py`: end-to-end integration tests for `ask_greenthumb_agent` covering composite multi-tool orchestration (`1042` + tulip bulbs), multi-turn STM session memory, human escalation (`1050`), and out-of-scope guardrails.
- `tests/test_api.py`: integration tests for `GET /health`, `POST /chat` (validation and structured JSON response), and `GET /history/{session_id}` (round-trip and `404` handling).

Run the full suite (requires a valid `OPENAI_API_KEY` in `.env`):

```bash
.\venv\Scripts\pytest.exe -v -W ignore
```

With the virtual environment activated, simply run `pytest -v -W ignore`.
`-W ignore` suppresses third-party deprecation warnings on Python 3.14 (`asyncio.iscoroutinefunction` called internally by `deepeval`, `langsmith`, and `chromadb`, and `langchain-community` migration notices) that are unrelated to the tests.

Run only offline unit tests (no API calls):

```bash
.\venv\Scripts\pytest.exe -v -W ignore tests/test_models.py tests/test_memory.py
```

### Code Quality (Ruff)

Check and format code while developing:

```bash
ruff check .
ruff format --check src
ruff format .
```
