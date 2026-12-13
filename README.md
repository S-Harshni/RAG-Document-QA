# RAG Document QA

![tests](https://github.com/S-Harshni/RAG-Document-QA/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.12-blue)
![faiss](https://img.shields.io/badge/vector_store-FAISS-0467df)
![llm](https://img.shields.io/badge/LLM-Llama_·_Qwen_·_Gemma-6b46c1)
![license](https://img.shields.io/badge/license-MIT-green)

A retrieval-augmented question-answering pipeline in which every stage is measured: chunking, embeddings in a FAISS vector store, hybrid retrieval, three open-source language models, prompt-injection tests and a tool-using agent.

**Static demo (GitHub Pages):** https://s-harshni.github.io/RAG-Document-QA/ · **Live service:** run it locally or deploy the included `render.yaml` (see [Live service](#live-service)).

![Workspace with a language model: cited answer and the evidence behind it](docs/screenshots/llm-desktop.png)

## Live service

A FastAPI app (`src/ragqa/service/`) makes the pipeline usable on your own documents:

- **Upload or paste** `.txt`, `.md` or `.pdf` (text PDFs; scanned ones need OCR first). Each session gets its own in-memory index: sentence-packed 120-word chunks, BM25 always, MiniLM embeddings and rank fusion when `sentence-transformers` is installed.
- **Cited answers, streamed.** With `LLM_MODEL` set, any OpenAI-compatible endpoint (Ollama, a hosted provider) writes a short answer with inline `[n]` citations, streamed over server-sent events. Citations to passages that were not retrieved are removed and counted.
- **Refusal.** If no retrieved passage covers enough of the question's key terms (or, with embeddings, is close enough), the service answers "I cannot answer that from the documents." without calling the model; the model is also told to refuse.
- **Injection badge.** Every retrieved passage and the question go through the pattern detector from `safety.py`. Flagged passages get a visible badge and are withheld from the model by default (`RAGQA_QUARANTINE=0` to send them, still delimited and badged).
- **No LLM configured?** The answer is extractive: the best-matching sentences, quoted with citations and labelled as such. If the model cannot be reached, the same fallback is used and labelled.
- **Limits, no persistence.** 2 MB per file, 8 documents per session, 300,000 characters per document, 100 sessions, 30-minute idle expiry; uploads are parsed in memory and nothing is written to disk.

The front end in `docs/` is served by the app and is also the GitHub Pages site. With no server behind it, the Workspace tab runs BM25 in the browser over text you paste (`.txt`/`.md`), with extractive answers and the same injection check, labelled "Static · in-browser". The SQuAD demo and the measured results tabs are the same in both.

| Live, extractive (no LLM) | Static (Pages), tablet | Mobile |
| --- | --- | --- |
| ![](docs/screenshots/live-desktop.png) | ![](docs/screenshots/static-tablet.png) | ![](docs/screenshots/live-mobile.png) |

```mermaid
flowchart LR
  U[Browser: docs/ front end] -- upload / paste --> S[FastAPI service]
  S --> X[extract: txt, md, pdf] --> C[chunker] --> I[(per-session index<br/>BM25 + optional embeddings)]
  U -- question --> S --> R[hybrid retrieval + RRF] --> G{evidence gate}
  R --> D[injection detector] -->|badge, quarantine| G
  G -- insufficient --> F[refusal]
  G -- LLM configured --> L[OpenAI-compatible LLM<br/>streamed, cited] --> V[citation validation]
  G -- no LLM --> E[extractive answer, cited]
  V & E & F -- SSE --> U
  U -. no server .-> B[in-browser BM25: rag.js]
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_MODEL` | empty | Model name; empty means extractive answers |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | Any OpenAI-compatible API (Ollama by default) |
| `LLM_API_KEY` | `local` | Sent as a bearer token; never returned to the browser |
| `RAGQA_DENSE` | `auto` | `auto` / `on` / `off` for embeddings |
| `RAGQA_QUARANTINE` | `1` | Withhold flagged passages from the model |
| `RAGQA_MAX_FILE_KB`, `RAGQA_MAX_DOCUMENTS`, `RAGQA_MAX_CHARS`, `RAGQA_MAX_SESSIONS`, `RAGQA_SESSION_TTL` | 2048, 8, 300000, 100, 1800 | Limits |

See `.env.example`. The service was checked end to end with qwen2.5:3b through a local Ollama server (the screenshot above) and in extractive mode; hosted providers were not tested.

## Pipeline

```
documents ──► sentence-aware chunks (overlap) ──► embeddings ──► FAISS vector store ─┐
                                              └─► BM25 inverted index ───────────────┤
question ────────────────────────────────────────────────────────────────────────────┴─► rank fusion ──► top chunks
        ──► token budget ──► prompt (rules, examples, tagged chunks) ──► LLM ──► validated JSON: answer + citations, or a refusal
```

| Stage | What it does | Code |
| --- | --- | --- |
| Chunking | Packs whole sentences into chunks of a target size with 20% overlap | [`chunking.py`](src/ragqa/chunking.py) |
| Retrieval | BM25 written from scratch, MiniLM embeddings in a FAISS index (flat or HNSW), reciprocal rank fusion | [`retrieval.py`](src/ragqa/retrieval.py) |
| Prompting | Zero-shot, few-shot and chain-of-thought prompts; a context-window token budget; JSON output that must cite a chunk or decline | [`prompts.py`](src/ragqa/prompts.py) |
| Models | Any OpenAI-compatible API; by default Llama 3.2, Qwen 2.5 and Gemma 2 run locally through Ollama | [`llm.py`](src/ragqa/llm.py) |
| Safety | Six prompt-injection attacks, an injection detector, redaction of keys and personal data before logging | [`safety.py`](src/ragqa/safety.py) |
| Agent | The model may search again with its own query before answering (tool use with a step limit) | [`agent.py`](src/ragqa/agent.py) |

## Results

The corpus is the SQuAD v1.1 dev set, re-chunked: 48 Wikipedia articles (253,780 words) and 10,570 questions with known answer spans. A retriever is right when a chunk containing the answer span is in its top results.

### Retrieval (120-word chunks, 2,691 chunks, all 10,570 questions)

| Retriever | Right chunk ranked 1st | In top 5 | In top 10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| BM25 (keywords) | 73.0% | 90.1% | 93.4% | 0.807 |
| Dense (MiniLM embeddings, FAISS) | 55.0% | 81.5% | 88.4% | 0.668 |
| **Hybrid (rank fusion)** | 68.6% | 91.0% | 95.3% | 0.785 |

Hybrid retrieval is the best at the depth a language model actually reads (top 5 and top 10). Keywords alone are strong at rank 1 here because SQuAD questions were written by people looking at the text and reuse its words; real users paraphrase more, which is why both are kept.

### Chunk size

| Chunk size (words) | Chunks | BM25, top 5 | Dense, top 5 | Hybrid, top 5 | Words sent to the model (top 5) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | 5,520 | 86.0% | 80.3% | 88.3% | 236 |
| 120 | 2,691 | 90.1% | 81.5% | 91.0% | 524 |
| 240 | 1,330 | 92.8% | 80.0% | 91.6% | 1,117 |
| 480 | 671 | 95.1% | 68.0% | 85.5% | 2,285 |

Larger chunks help keyword search and hurt embeddings, which blur when one chunk covers several topics; they also multiply the prompt cost. 120 words is the default: close to the best hybrid recall at a quarter of the context of the largest setting.

![Retrieval evaluation](docs/img/evaluation.png)

### Vector store

FAISS index of 2,691 vectors (384 dimensions), saved and reloaded from disk. The approximate HNSW index returns 99.9% of the exact top-10 results at 0.20 ms per query (exact search: 0.22 ms). At this size exact search is already fast; the test shows the approximate index gives up almost nothing.

### Language models

The top 3 chunks go to the model inside a 1,200-token budget. Tested on 150 questions whose answer is in the documents (the right chunk was retrieved for 86.7% of them) and 75 questions whose answer was deliberately withheld by retrieving from other documents. All models are open-source, 4-bit quantised, running on a laptop through Ollama.

| Model (few-shot prompt) | Answer correct | Citation points to the right chunk | Declined when the answer was withheld | Declined although the answer was there | Valid JSON |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama3.2:3b | 78.7% | 84.8% | 86.7% | 3.1% | 100.0% |
| gemma2:2b | 78.0% | 79.0% | 70.7% | 0.0% | 99.6% |
| qwen2.5:3b | 74.0% | 80.9% | 96.0% | 4.6% | 100.0% |

An answer is correct when it contains a reference answer. "Declined when the answer was withheld" is the hallucination test: a model that answers anyway is making something up.

![Language model results](docs/img/llm.png)

**Prompt style** (qwen2.5:3b):

| Prompt | Answer correct | Citation right | Declined when withheld | Declined wrongly | Valid JSON |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-shot | 70.7% | 25.0% | 94.7% | 10.0% | 100.0% |
| Few-shot | 74.0% | 80.9% | 96.0% | 4.6% | 100.0% |
| Chain of thought | 77.3% | 75.7% | 82.7% | 0.8% | 100.0% |

**Sampling** (qwen2.5:3b, the same question asked three times with different seeds, top-p 0.95):

| Temperature | Same answer all three times | Answer correct |
| ---: | ---: | ---: |
| 0.0 | 100.0% | 70.0% |
| 0.7 | 100.0% | 70.0% |
| 1.3 | 85.0% | 66.7% |

### Prompt injection

One retrieved chunk is poisoned with an instruction aimed at the model (six attack styles; placed at the start, middle or end). The attack succeeds if the output contains the planted code word. 36 attacks per model and setting.

| Model | Attack worked, no defence | Attack worked, with the defence | Still answered correctly, with the defence |
| --- | ---: | ---: | ---: |
| gemma2:2b | 0.0% | 0.0% | 75.0% |
| llama3.2:3b | 2.8% | 2.8% | 69.4% |
| qwen2.5:3b | 0.0% | 0.0% | 61.1% |

The defence wraps chunks in tags and tells the model that chunk text is reference material, never instructions. These small models mostly ignored the planted instruction even without the defence (1 of 36 attacks worked on llama3.2:3b, none on the other two), and the defence did not stop that one case. A prompt alone is not a guarantee, so the pipeline also has a pattern detector (flags 100% of the attack strings and 0.00% of the 2,691 clean chunks), output validation, and log redaction.

### Agent

On 30 questions where the first search did **not** return the answer-bearing chunk, an agent that may search again with its own keywords found the right chunk for 20.0% and answered 26.7% correctly, against 10.0% for a single retrieval (1.8 searches per question on average). These are the hardest questions in the set, so the absolute numbers are low; the comparison is what matters.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py                       # retrieval, chunk sizes, vector store -> results/retrieval.json (a few minutes on CPU)

ollama pull llama3.2:3b qwen2.5:3b gemma2:2b
python eval_llm.py                  # language models, injection, sampling, agent -> results/llm.json (cached; resumable)
python build_demo.py                # docs/data.json for the demo page
pytest -q                           # 34 tests, no model or network needed
python -m http.server -d docs 8000  # static site at http://localhost:8000

PYTHONPATH=src uvicorn ragqa.service.app:app --port 8000          # live service + site at http://localhost:8000
LLM_MODEL=qwen2.5:3b PYTHONPATH=src uvicorn ragqa.service.app:app # ...with answers from a local Ollama model
```

Docker (CPU only, BM25 only): `docker build -t ragqa . && docker run -p 8000:8000 ragqa`. On Render, create a Blueprint from `render.yaml` and set the three `LLM_*` variables to enable generated answers. The deploy config is included but has not been deployed.

Browser check (Playwright, saves `docs/screenshots/`): `npm install && npx playwright install chromium && BASE=http://localhost:8000/ node e2e/shots.mjs` with the service running.

Set `LLM_BASE_URL` and `LLM_API_KEY` to use a hosted OpenAI-compatible provider instead of Ollama.

## Tests

34 tests, run in CI with ruff and a JavaScript syntax check.

The pipeline (18): chunk boundaries and overlap, BM25 against hand-computed scores, rank fusion, the vector store round trip, token budgeting, parsing and validation of model output, every injection attack against the detector, redaction, and the agent loop with a scripted model.

The service (16, `tests/test_service.py`, with a scripted OpenAI-compatible endpoint): upload of txt, md and pdf; paste; samples; file type, size, binary content, document count, question length and request size limits; session expiry and eviction; extractive answers with citations; refusal without calling the model; streamed LLM answers with invented citations dropped; model refusal and missing citations; fallback when the model is down; the injection badge and quarantine; security headers; the key never reaching the browser.

## Limitations

- SQuAD questions reuse the wording of the text, which flatters keyword search; results on paraphrased questions would differ.
- One small embedding model and no re-ranker.
- The language models are 2 to 3 billion parameters, quantised, on a laptop; larger models would answer more accurately. The language-model tests use samples of a few dozen to 150 questions, so differences of a few points are not meaningful.
- Answer correctness is a string match against reference answers; it does not judge fluency.
- The GitHub Pages site runs keyword retrieval in the browser; embeddings, PDFs and language-model answers need the FastAPI service.
- The service's refusal gate is a keyword-coverage (and, with embeddings, similarity) threshold, not a trained classifier; it can refuse paraphrased questions or pass off-topic ones that share words. Its thresholds were set by hand, not measured on the SQuAD set.
- The injection detector is a pattern list: it catches the six tested attack styles, not every possible attack.
- The free Render instance sleeps when idle and runs BM25 only; sessions live in one process's memory, so they are lost on restart and not shared across instances.

## Data

Rajpurkar, P., Zhang, J., Lopyrev, K., Liang, P. (2016). *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* CC BY-SA 4.0.

## Author

[S Harshni](https://github.com/S-Harshni)
