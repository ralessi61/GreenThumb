# Relazione Tecnica — GreenThumb Marketplace AI Customer Support Assistant

## 1. Panoramica del Progetto

**GreenThumb Marketplace AI Customer Support Assistant** è un assistente conversazionale basato sul paradigma **ReAct** (*Reasoning + Acting*) progettato per automatizzare il servizio clienti di un e-commerce specializzato in articoli per il giardinaggio (sementi, bulbi, terricci, concimi, attrezzi, irrigazione e difesa biologica).

Il sistema risponde a tre esigenze operative principali:
1. **Consulenza agronomica stagionale e domande tecniche sui prodotti**, basata su Retrieval-Augmented Generation (RAG) sopra una knowledge base di 32 documenti aziendali.
2. **Gestione stato ordini, spedizioni, resi e rimborsi**, combinando interrogazioni strutturate sull'archivio ordini (`orders.json`) con le policy aziendali.
3. **Escalation a operatore umano** per anomalie critiche (ritardi > 7 giorni, merce danneggiata o importi > 100 EUR, ordini inesistenti già pagati, pratiche fiscali B2B/SDI) e richieste fuori dominio.

### Stack Tecnologico
- **Orchestrazione Agente**: LangChain (`create_agent`, `init_chat_model("gpt-4o", temperature=0)`) + **LiteLLM** (`completion` in modalità JSON come fallback).
- **Long-Term Memory (RAG)**: ChromaDB in-process con metrica `cosine` + `OpenAIEmbeddings("text-embedding-3-small")` + `RecursiveCharacterTextSplitter`.
- **Short-Term Memory (STM)**: `SessionManager` custom con `trim_messages` di LangChain e conteggio dei token tramite `tiktoken`.
- **Validazione & Contratti**: Pydantic v2 (`ChatRequest`, `AgentResponse`).
- **Valutazione Quantitativa**: **RAGAS** (`Faithfulness`, `ResponseRelevancy`, `LLMContextRecall`) + **DeepEval** (`AnswerRelevancyMetric`) + accuratezza di escalation.
- **API & Qualità del Codice**: FastAPI + Uvicorn, `pytest` (24 test automatici), `ruff` (lint, format).

---

## 2. Architettura ReAct e Tool

```mermaid
flowchart LR
    C["Client / Swagger / Colab"] --> API["FastAPI (api.py)<br/>POST /chat, GET /history, GET /health"]
    API -->|"asyncio.to_thread + timeout 30s"| AG["ReAct Agent (agent.py)<br/>gpt-4o (temp=0)"]
    STM["SessionManager STM (memory.py)<br/>trim_messages + tiktoken (800 tok)"] <--> AG
    AG --> T1["search_catalog_kb<br/>ChromaDB cosine (k=5, thr=0.30)"]
    AG --> T2["get_order_status<br/>orders.json (22 ordini)"]
    AG --> T3["escalate_to_human<br/>ticket + turn_state['escalated']=True"]
    AG -->|"JSON non valido?"| FB["LiteLLM Fallback<br/>gpt-4o-mini json_object"]
    AG --> GD["Guardrail Deterministici<br/>filtro sources + force needs_human"]
    FB --> GD
    GD --> OUT["AgentResponse (Pydantic)<br/>answer, confidence, sources, needs_human"]
    OUT --> API
```

### I 3 Tool Implementati (`src/greenthumb/tools.py`)
1. **`search_catalog_kb(query: str)`**: esegue la sanitizzazione dell'input, interroga ChromaDB (`k=5`, soglia di similarità `0.30`), traccia in liste di turno i percorsi reali (`retrieved_sources_in_turn`) e i testi dei chunk (`retrieved_contexts_in_turn`) e restituisce i passaggi formattati con intestazione `Source:`.
2. **`get_order_status(order_id: str)`**: sanitizza l'input, normalizza l'identificativo tramite regex (`re.findall(r"\d+", ...)`, gestendo prefissi come `#1042` o payload non validi), ricerca l'ordine in `src/data/orders.json` e salva il record JSON nei contesti per valutazione RAGAS.
3. **`escalate_to_human(reason: str, order_id: str = "N/A")`**: registra l'escalation nel logger strutturato e imposta il flag deterministico `turn_state["escalated"] = True`.

### Sicurezza e Logging
- **Input Sanitization**: `sanitize_input()` rimuove caratteri tipici di SQL/prompt injection (`'`, `"`, `;`, `--`, `/*`, `*/`) e limita la lunghezza a 100 caratteri nei tool; `ChatRequest` rifiuta messaggi vuoti e tronca a 500 caratteri.
- **Protezione Dati Sensibili**: `logging_config.py` include un `SensitiveDataFilter` che maschera automaticamente chiavi API e indirizzi email prima della scrittura su console e file di log.

---

## 3. Knowledge Base (LTM) e Scelte di Retrieval

### Dataset Sintetico (`src/data/`)
- **Knowledge Base (`src/data/kb/`)**: **32 file Markdown** suddivisi in 13 guide agronomiche (`guides/`, inclusa `guides/bulbi_autunnali.md`), 13 schede prodotto (`products/`) e 6 policy aziendali (`policies/`). Lunghezza documenti: min 640 caratteri, media **1.137 caratteri**, max 2.238 caratteri (14 documenti su 32 sotto i 1.000 caratteri).
- **Archivio Ordini (`src/data/orders.json`)**: **22 ordini** (`1042`–`1063`) che coprono integralmente i 5 stati richiesti (`in_preparation`, `shipped`, `delivered`, `return_requested`, `refunded`), inclusi il caso di riferimento `1042` (*spedito, consegna domani*), `1050` (*fermo 8 giorni > 100 EUR*) e `1060` (*vasi spaccati, 112 EUR*).

### Chunking, Spazio Metrico e Soglia (`src/greenthumb/rag.py`)
- **Chunking (`chunk_size=500`, `chunk_overlap=80`)**: dato che la dimensione media dei documenti è ~1.137 caratteri, un chunk da 1.000 avrebbe indicizzato metà dei file come blocco unico; `500` caratteri con overlap di `80` (**16%**, pienamente nella fascia consigliata 10–20%) genera **111 chunk** coerenti con le singole sezioni Markdown.
- **Spazio `cosine` invece di L2 di default**: con la distanza L2 di default di ChromaDB, `similarity_search_with_relevance_scores` produceva punteggi negativi (`-0.13`) e warning su query fuori dominio. Impostando `collection_metadata={"hnsw:space": "cosine"}` con `text-embedding-3-small`, i punteggi risultano ben calibrati in `[0, 1]` con uno stacco netto tra domande in-domain (**`0.45–0.75`**) e domande fuori scope (**`0.18–0.25`**).
- **Soglia `SCORE_THRESHOLD = 0.30`**: filtra in modo pulito il 100% dei chunk su query fuori dominio (es. `0/5 chunk` sulla domanda GPU NVIDIA) senza tagliare policy o domande multi-parte in dominio.

---

## 4. Memoria a Breve Termine (STM) e Output Strutturato

### Scelta STM (`src/greenthumb/memory.py`)
La memoria conversazionale di sessione (`SessionManager`) utilizza **`trim_messages`** con strategia `"last"`, budget `STM_MAX_TOKENS = 800`, conteggio tramite **`tiktoken`** e vincolo `start_on="human"`.

**Perché `trim_messages` invece di `SummaryBufferHistory`**:
- Le conversazioni di Customer Care e-commerce sono brevi/medie (2–6 turni) e richiedono bassa latenza durante i picchi stagionali (nessuna chiamata LLM aggiuntiva di summarization ad ogni turno).
- Evita che una sintesi automatica alteri dati puntuali critici (codici ordine, SKU, prezzi, dosaggi).
- I fatti di dominio persistenti sono già gestiti dalla LTM vettoriale (ChromaDB).

### Output JSON Deterministico e Guardrail (`src/greenthumb/models.py`, `src/greenthumb/agent.py`)
- **Validazione Pydantic**: `AgentResponse` impone i campi `answer`, `confidence` (`"high" | "medium" | "low"`), `sources` e `needs_human`, con un `@model_validator` che forza automaticamente `needs_human = True` quando `confidence == "low"`.
- **Fallback LiteLLM**: se l'output grezzo del loop ReAct non è JSON valido o fallisce la validazione Pydantic, viene invocato `litellm.completion(..., response_format={"type": "json_object"})` con `gpt-4o-mini` per normalizzare la risposta nello schema previsto.
- **Anti-allucinazione su `sources`**: il campo `sources` viene filtrato deterministicamente in Python lasciando **solo** i percorsi effettivamente presenti in `retrieved_sources_in_turn`.
- **Enforcement su `needs_human`**: se durante il turno è stato invocato `escalate_to_human`, `turn_state["escalated"]` forza `output["needs_human"] = True` impedendo al modello di resettarlo a `false`.

---

## 5. Valutazione Quantitativa (RAGAS + DeepEval) ed Esperimento `v1` vs `v2`

La valutazione è stata eseguita con `src/greenthumb/evaluation.py` su un dataset di **15 casi** (`src/data/eval_dataset.json`) che copre: consulenza agronomica, schede prodotto, policy resi, lookup ordini, query composite multi-tool (`#1`, `#10`), anomalie critiche > 100 EUR (`#12`, `#13`), ordine inesistente (`#11`), pratica amministrativa B2B/SDI (`#14`) e domanda fuori scope (`#15`).

### Ciclo di Ottimizzazione Basato su Metriche (`v1` → `v2`)
1. **Baseline `v1` (`k=3`)**: ha raggiunto `100%` di Escalation Accuracy e `0.905` su DeepEval, ma RAGAS ha acceso due spie (`Context Recall = 0.844`, `Faithfulness = 0.760`). L'ispezione caso per caso in `eval_results.json` ha rivelato due colli di bottiglia precisi:
   - **Caso #4 (clorosi ferrica ortensia)**: con `k=3` il chunk sul *Ferro Chelato EDDHA (`GT-FERT-303`)* rimaneva appena fuori dai top-3.
   - **Caso #7 (reso cesoie + bulbi + rimborso)**: con `k=3` mancava la sezione dei **30 giorni** per gli attrezzi sigillati, portando l'LLM ad estendere erroneamente i **14 giorni** dei bulbi anche alle cesoie.
2. **Iterazione `v2` (`k=5` + regola anti-estrapolazione nel `SYSTEM_PROMPT`)**: alzato il retrieval a `k=5` in `tools.py` e aggiunta nel `SYSTEM_PROMPT` una regola generale che vieta di estendere numeri/tempistiche di una categoria ad altre categorie non citate nei chunk.

### Tabella Comparativa dei Risultati Reali (15 Casi)

| Metrica | Baseline `v1` (`k=3`) | **Versione `v2` (`k=5` + grounding)** | Delta |
| :--- | :---: | :---: | :---: |
| **Escalation Accuracy** (`needs_human`) | **100.0%** (15/15) | **100.0%** (15/15) | Stabile |
| **RAGAS `Context Recall`** | 0.844 | **0.917** | **+0.073** |
| **RAGAS `Faithfulness`** | 0.760 | **0.802** | **+0.042** |
| **RAGAS `Response Relevancy`** | 0.619 | **0.579** | -0.040 |
| **DeepEval `AnswerRelevancy` (mean)** | 0.905 | **0.882** (10/15 casi a `1.00`) | -0.023 |
| **Quality Gate Score pesato** *(sez. 7)* | 0.891 | **0.918** | **+0.027** |

**Verifica qualitativa sui casi critici in `v2`**:
- **Caso #4**: ora consiglia correttamente il **Ferro Chelato** alla dose esatta di **5 g in 5 litri d'acqua ogni 10 giorni per 3 applicazioni** (`DeepEval = 1.00`).
- **Caso #7**: distingue correttamente **30 giorni** per le cesoie sigillate, **14 giorni** per i bulbi danneggiati e **5 giorni lavorativi** per il rimborso (`DeepEval = 1.00`).
- **Multi-tool (`#1`, `#10`, `#12`, `#13`)**: routing multi-tool eseguito senza errori con `DeepEval` tra `0.80` e `1.00`.

### Punti Deboli Emersi dall'Analisi
1. **Penalizzazione delle metriche sui rifiuti corretti (`#14`, `#15`)**: RAGAS `ResponseRelevancy` applica una *noncommittal penalty* (`0.0`) alle risposte di rifiuto/escalation (*"non posso aiutarti..."*), trascinando la media globale a `0.579` pur trattandosi del comportamento desiderato (`Escalation Accuracy = 100%`). Analogo effetto si osserva su DeepEval (`0.67` su `#14` e `0.50` su `#15`).
2. **Varianza dell'LLM-as-a-Judge**: su risposte sintetiche o con dettagli utili aggiuntivi (es. Caso `#3`), `gpt-4o-mini` introduce una varianza fisiologica di `±0.05–0.10` tra run successivi.
3. **Trade-off `k=5` senza reranker**: aumentare `k` da `3` a `5` risolve il recall su domande multi-parte (`0.917`), ma introduce chunk di contorno che aumentano leggermente il consumo di token nel contesto ReAct.

---

## 6. Deploy API Locale (FastAPI) e Verifica Automatica

Il servizio HTTP è esposto in `src/greenthumb/api.py`:
- **`POST /chat`**: valida il payload tramite `ChatRequest`, esegue `ask_greenthumb_agent` in `asyncio.to_thread` protetto da `asyncio.wait_for(..., timeout=30.0)` (restituendo `HTTP 504` in caso di timeout e `HTTP 500` controllato senza leak di stack trace) e ritorna `{session_id, answer, confidence, sources, needs_human}`.
- **`GET /history/{session_id}`**: restituisce la cronologia STM serializzata della sessione (`HTTP 404` se inesistente).
- **`GET /health`**: verifica lo stato operativo del servizio e il numero di vettori indicizzati in ChromaDB (`indexed_chunks: 111`).

### Qualità del Codice e Test
- **Suite `pytest`**: **24/24 test passati** (`tests/test_models.py`, `tests/test_memory.py`, `tests/test_tools.py`, `tests/test_agent.py`, `tests/test_api.py`).
- **Linting & Formatting**: `ruff check .` e `ruff format --check .` superati con zero segnalazioni; tutte le funzioni/classi seguono convenzioni `snake_case`/`CamelCase` e dispongono di docstring in inglese.

---

## 7. Miglioramenti Futuri e Roadmap MLOps

1. **Hybrid Search (BM25 + Dense RRF) + Cross-Encoder Reranking**:
   - Sostituire il solo retrieval denso con una pipeline a due stadi: recupero iniziale ampio (`initial_k = 15`) che fonde ricerca semantica (ChromaDB/Qdrant) e ricerca lessicale (BM25) tramite **Reciprocal Rank Fusion (RRF)** — utile per codici SKU esatti, numeri e sinonimi come *"cesoie"* ↔ *"attrezzi"* — seguito da un **Cross-Encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) che seleziona i soli top `final_k = 5` chunk più pertinenti, alzando insieme `Context Recall`, `Context Precision` e `Faithfulness`.
2. **Quality Gate Automatico in CI/CD (LLMOps)**:
   - Integrare la valutazione in pipeline CI/CD con una logica di promozione automatica **v1 vs v2** basata su tre pilastri:
     - **Hard Gates bloccanti**: `escalation_accuracy == 1.0`, `context_recall >= 0.85`, `faithfulness >= 0.80`.
     - **Score pesato di dominio** (empirico, tarato sul rischio del customer care e-commerce):
       `0.35 * escalation_accuracy + 0.30 * context_recall + 0.20 * faithfulness + 0.15 * deepeval_relevancy_mean`
       (con margine di tolleranza `±0.01` per il rumore del giudice LLM: nel nostro esperimento `v1 = 0.891` viene bocciata sull'hard gate di recall, mentre `v2 = 0.918` viene promossa automaticamente).
     - **Separazione metrica & Golden Assertions**: calcolare RAGAS/DeepEval separatamente sui soli casi `in_scope` (lasciando gli `out_of_scope` all'`escalation_accuracy`) e affiancare asserzioni deterministiche sui casi critici (es. verifica puntuale di `30`, `14` e `5` giorni sul Caso `#7`).
3. **Infrastruttura di Produzione**:
   - Migrazione della STM da dizionario in-memory a **Redis** (per supporto multi-worker e persistenza tra riavvii) e della LTM a **Qdrant / ChromaDB persistente**.
   - Integrazione dei tool con API reali di OMS/ERP, corrieri (BRT, GLS, SDA) e ticketing Customer Care (Zendesk/Freshdesk).
   - Osservabilità completa tramite tracing (LangSmith / OpenTelemetry) e containerizzazione con Docker / Docker Compose.
