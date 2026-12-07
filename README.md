# GreenThumb Marketplace — AI Customer Support Assistant

Conversational ReAct AI assistant for **GreenThumb Marketplace**, an e-commerce store specialized in gardening supplies (seeds, bulbs, tools, pots, soils, and fertilizers). Built with **LangChain**, **LiteLLM**, **ChromaDB**, **Pydantic**, **FastAPI**, **RAGAS**, and **DeepEval**.

### Features
- **Seasonal Agronomic Advice & Product Q&A**: technical support on catalog items and cultivation guides via RAG over 32 Markdown documents.
- **Order Tracking, Shipping, Returns & Refunds**: real-time order lookup (`orders.json`) combined with company shipping and return policies.
- **Automatic Human Escalation**: seamless handoff to a human Customer Care operator for critical issues, high-value claims, or out-of-scope requests.
- **Production-Ready Architecture**: FastAPI local deployment, explicit STM/LTM memory, Pydantic-validated JSON structured output, and quantitative evaluation with RAGAS and DeepEval.

### Installation
To set up the GreenThumb application locally, follow these steps:
1. Clone the repository:
   ```
   git clone
    ```
the requiments.txt file to install the necessary dependencies, fixed version in order to avoid problem with future updates, and ensure compatibility with the application.
   ```
pip install -r requirements.txt
   ```
### check and format code while developing
   ```
ruff check .   
ruff format --check src
ruff format .
   ```
Start with k=3 (or 4) to balance recall and token budget in the ReAct loop, then evaluate it with RAGAS in Step 8 —
if LLMContextRecall is below 0.80, increase k from 3 to 5 (or add a reranker), demonstrating a metrics-driven approach.

### Running Tests

The `tests/` directory contains the `pytest` suite covering Pydantic validation, Short-Term Memory trimming, and the LangChain tools (order lookup, RAG retrieval with cosine threshold, input sanitization, and human escalation):

- `tests/conftest.py`: configures `src/` on `sys.path` and shared fixtures (`session_manager`).
- `tests/test_models.py`: validates `ChatRequest` (default `user_id="guest"`, whitespace stripping, truncation, blank rejection) and `AgentResponse` (`confidence="low"` enforcing `needs_human=True`).
- `tests/test_memory.py`: verifies `SessionManager` lifecycle, token-based `trim_messages` budget compliance (`start_on="human"`), and JSON serialization.
- `tests/test_tools.py`: verifies `sanitize_input`, `get_order_status` (`1042`, `#1042` with SQL injection payload, missing `9999`), `search_catalog_kb` (in-domain source tracking and out-of-scope threshold filtering), and `escalate_to_human`.
- `tests/test_agent.py`: end-to-end integration tests for `ask_greenthumb_agent` covering composite multi-tool orchestration (`1042` + tulip bulbs), multi-turn STM session memory, human escalation (`1050`), and out-of-scope guardrails.

Run the full suite (requires a valid `OPENAI_API_KEY` in `.env` for the RAG tests in `test_tools.py`):

```bash
.\venv\Scripts\pytest.exe -v -W ignore
```

With the virtual environment activated, simply run `pytest -v -W ignore`. `-W ignore`: 
On Python 3.14 + third-party dependencies (deepeval, langsmith, chromadb) `asyncio.iscoroutinefunction` was marked as deprecated 
(it will be removed in Python 3.16), but deepeval , langsmith and chromadb still call it internally.
langchain-community: warns about the upcoming migration to standalone packages (e.g. `langchain-chroma`).
The -W ignore flag suppresses these warnings, which are not relevant to the tests.

Run only offline unit tests (no API calls):

```bash
.\venv\Scripts\pytest.exe -v -W ignore tests/test_models.py tests/test_memory.py
```
