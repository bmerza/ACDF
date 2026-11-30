# ACDF — Implementation decisions + real-time web dashboard

> Document derived from `spec.md` (original Romanian version kept in `spec.ro.md`).
> All decisions below are final for the MVP, with trade-offs marked explicitly.
> Working environment: **Mac mini M4, 16 GB RAM, local only**.

---

## 1. Context and constraints

- The source of truth is `/Users/bmerza/Downloads/ACDF/spec.md` (English translation) / `spec.ro.md` (original).
- Everything runs locally on the M4; **no cloud, no external GPU, no CUDA/PyTorch**.
- Target memory budget: **~5–6 GB** of 16 GB.
- The user sees **everything in real time** in a web dashboard (new decision relative to the spec).
- No blocking questions remain; assumptions are documented in §9.

---

## 2. Architectural decisions (final)

| Topic | Choice | Rationale |
|---|---|---|
| Specialization variant | **A — LoRA** | Native `mlx-lm` support on Apple Silicon; base stays untouched; adapter ~2–40 MB |
| Foundation Model | **Qwen2.5-7B-Instruct, 4-bit (MLX)**, ~4.0 GB | Fits in 16 GB; permissive license; strong on code + general tasks |
| Semantic index | Embeddings from the model's own hidden states → clustering → LLM-generated labels | Automatically derived, never hand-written ✔ |
| Index freshness | SHA-256 fingerprint of (model id + seed docs + corrections); cache invalidated and rebuilt in the background | A saved correction or corpus change really changes the map ✔ |
| Vector storage | `numpy` (`.npy`) + JSON metadata, cosine via matmul | No FAISS/Chroma; the corpus is small |
| Domain boundary | Defined by the **adapter's training data**, not an ontology | Resolves “Python vs. medicine”: a medical task in Python ⇒ composition |
| “Expert in a few seconds” | Instant switch (adapter load + profile); real training runs in the background | Criterion #2 reinterpreted transparently (§9) |
| Demo readiness | 3 instant profiles: `Python`, `LinuxKernel`, `Rust`; `Tune` produces the real adapter in the background | Switch < 1 s, no pre-training |
| Thinking Modes | Output formatters (prompt + structure), not a new architecture | Simplest option; Code / AST / Graph |
| Self-improvement | Per-session correction buffer → small LoRA update at the end | Base untouched ✔ |
| Expert composition | **Weighted LoRA delta-merge** (A/B concatenation) | Follows naturally from choice A; satisfies criterion #5 |
| Evaluation | ACDF demo, full Magicoder, OOD set, latency, consistency, compression | Operational definitions in §7 |
| Real-time transport | **SSE** (Server-Sent Events), not WebSocket | One-way is sufficient; no build step |
| Dashboard frontend | HTML + CSS + vanilla JS, SVG + canvas, served by FastAPI | No React/CDN/npm; one-command startup |

---

## 3. Software stack

```
Python 3.11+
├── mlx, mlx-lm          # inference + LoRA on Apple Silicon
├── numpy                # vectors, cosine, metrics
├── scikit-learn         # KMeans for the index
├── fastapi, uvicorn     # API + SSE + static files
└── (no torch, no cuda, no node/npm)
```

Frontend: `web/index.html`, `web/app.js`, `web/style.css` — served by the same FastAPI
process at `http://127.0.0.1:8000`. No authentication (localhost only).

---

## 4. Architecture

```
                           ┌──────────────────────────────┐
   Browser (dashboard) ◄───┤  SSE /events   +   GET/POST  │
                           └──────────────┬───────────────┘
                                          │
                               ┌──────────▼──────────┐
                               │  FastAPI server.py  │
                               │  + EventBus (ring)  │
                               └──────────┬──────────┘
                                          │
                               ┌──────────▼──────────┐
                               │    ACDF Runtime     │
                               └──────────┬──────────┘
     ┌──────────────┬──────────────┬──────┴──────┬──────────────┬──────────────┐
     │ Foundation   │ SemanticIndex│ ExpertReg. │ Inference    │ Evaluator    │
     │ (mlx-lm Q4,  │ (embed →     │ (adapters  │ (modes +     │ (benchmarks  │
     │  read-only)  │  cluster →   │  + profile)│  streaming)  │  + metrics)  │
     │              │  label →     │            │              │              │
     │              │  fingerprint)│            │              │              │
     └──────────────┴──────────────┴──────┬──────┴──────────────┴──────────────┘
                                          │
                               ┌──────────▼──────────┐
                               │ SelfImprovement    │
                               │ (buffer → tune)    │
                               └────────────────────┘
```

**EventBus**: one `asyncio.Queue` per client + a ring buffer of the last 200 events.
On connect, the client receives a full `snapshot`, then deltas over SSE.

---

## 5. Main flows

### 5.1 Startup
1. Load the Q4 model in MLX.
2. Load the semantic index (or build it from live embeddings if the fingerprint changed).
3. Load adapters from `data/adapters/`.
4. Emit `snapshot` → the dashboard draws all panels.

### 5.2 Domain selection
`POST /api/experts/select { "domain": "Python" }`
→ find/load adapter → `state: creating|ready` → `expert` event.

### 5.3 Streaming chat
`POST /api/chat { "domain", "mode", "message" }` → `text/event-stream`
→ `stage` events (Step 1→2→3), then `token`, then `metric` and `result`.

### 5.4 Background training
`POST /api/experts/{id}/tune` → background task → progress via `stage`, completion via `expert`.

### 5.5 Composition
`POST /api/experts/compose { "ids": [...], "weights": [...] }`
For each adapter i: `ΔWᵢ = Bᵢ Aᵢ`. The linear merge is exact:
`A_merged = [w₁A₁ ; w₂A₂ ; …]`, `B_merged = [B₁ B₂ …]` ⇒ `B_merged·A_merged = Σ wᵢ·BᵢAᵢ`.
Saved as a new versioned adapter (`ExpertPythonLinux_v1`).

### 5.6 Self-improvement
User correction → `errors` buffer → at session end, if there are ≥ N samples, a few
LoRA steps on the buffer → `expert` event with `version+1`. A correction also changes
the index fingerprint, so the knowledge map is rebuilt in the background immediately.

The `Tune` training set, in order: up to 32 external examples from the GUI-selected
source (local Magicoder or `train.jsonl`), 6 index documents, then session corrections.
The `magicoder-all` / `magicoder-python-all` sources use all examples (75,197 / 38,284).
`iters` means optimizer steps; when `epochs > 0` it is derived as
`epochs × (N // effective_batch)`.

### 5.7 Runtime settings selectable from the GUI

`POST /api/settings` applies without restart: model (`7B Q4`, `0.5B Q4`, `fake`),
training profile (`demo`, `python-38k`), training source, evaluation dataset,
`epochs`, `iters` (optimizer steps), `batch_size`, `grad_accumulation_steps`,
`max_seq_length`, `learning_rate`, `lora_rank`, `lora_alpha`, `lora_dropout`,
`warmup_ratio`, `eval_every`, `temperature`, `max_tokens`. `scale` is derived as
`alpha / rank` (mlx-lm 0.32 does not accept `alpha` directly). Changing the model,
rank, alpha or dropout triggers `_switch_model()`: the new base loads in a thread,
the index is recomputed with its embeddings, and the registry resets to profile-only
experts (old adapters have a different architecture).

The `device` selector (`gpu` / `cpu`) controls `mx.set_default_device()` and one cached
thread-unsafe MLX stream per device, used by loading, inference and training (without it
MLX 0.32 raises `There is no Stream(gpu, N) in current thread` when loading and generation
run in different threads). Generation uses a **single persistent worker thread** and passes
that stream explicitly to `stream_generate()` / `generate()`. Previously every benchmark
example started a new thread, and `mlx-lm` created a new `ThreadLocalStream` (and Metal
context) for it; long runs could produce macOS warnings such as
`Context leak detected, CoreAnalytics returned false`. Switching reloads the base in the
background via `_switch_device()`, stops the old worker with `foundation.close()`, keeps
the index and adapters, and `/api/state` exposes `devices` and `device_active`.
If Metal is unavailable, `gpu` automatically falls back to `cpu`.

#### Profile `python-38k`

Follows the QLoRA recommendation for a Python specialist: 38,284 examples, 2 epochs,
micro batch 4 × grad accum 4 = 16, lr 2e-4 with 3% warmup, rank 64 / alpha 128
(`scale=2.0`), dropout 0.05, validation every 200 steps. This yields 2,392 steps/epoch
and 4,784 total steps. In `mlx-lm`, `TrainingArgs.iters` counts micro-batches, so it is
set to `4,784 × 4 = 19,136`; the callback converts progress back to optimizer steps.
`warmup_ratio` is implemented as a scheduler in `optim.Adam` using only MX operations
(`step.astype(mx.float32)`, `mx.minimum`) — no `float(step)` or `.item()` — so
`mx.compile` never raises `[eval] Attempting to eval an array during function
transformations`. Tokenizing the 38K examples happens in the worker thread so SSE stays responsive.

`POST /api/evaluate {dataset, background}` selects the dataset. For
`magicoder-local`, `magicoder-python` and `magicoder-rust`, `background` defaults to
`true`: **all** 75,197 examples (or the domain subset) run without blocking HTTP, with
`stage` progress events (`done/total`) and `log` updates every ~5%.
`POST /api/evaluate/stop` sets `_eval_cancel`, and `Evaluator.run()` stops after the
current example. `details` results are not stored in `state.metrics` (they would bloat
the SSE snapshot); only the summary is kept. The full report — including per-case
answers — is written to `data/evaluations/<dataset>-<timestamp>.json`, and its path is
published back in the final `stage` event and Metrics panel.

The benchmark summary includes a single `quality_score`:
`0.6 × accuracy + 0.2 × consistency + 0.2 × ood_refusal` (0–1). Stopped runs are flagged
`quality_scope: "partial"` and scored from accuracy only, since the stability/refusal
probes never ran.

The dashboard has a **Live Progress** panel fed by the same `stage` events: tuning sends
`iteration/total` (optimizer steps converted from micro-batches) and evaluation sends
`details.done/total`. Both publish `elapsed_s` and `eta_s`
(`elapsed × steps_left / steps_done`), displayed as elapsed/remaining text. The bar
explicitly handles `running`, `progress`, `done`, `stopped` and `error`.

### 5.8 Dynamic semantic index and drill-down

`SemanticIndex` never reads a hand-authored hierarchy:

- `collect_docs()` merges `data/corpus/seed.json` and `data/sessions/errors.jsonl`,
  deduplicated by (domain, text);
- `FoundationModel.embed()` produces real vectors from hidden states (masked mean
  pooling, L2-normalized), cached in `data/index/embeddings.npy`;
- `KMeans` assigns clusters, and `_auto_labels()` asks the Foundation Model for a
  two-word label per cluster with a majority-domain fallback;
- `fingerprint()` hashes model id + documents; `load_or_build()` compares it with the
  cached `meta.fingerprint` and rebuilds on any mismatch (or when `force=True`);
- concurrent rebuild requests are coalesced in `Runtime.rebuild_index()`; corrections
  and completed tuning call it automatically; `stage(index_rebuild)` and
  `knowledge_map` events publish progress and the new map;
- `node(node_id)` returns type, breadcrumb path, children, documents and metadata for
  real root → cluster → document drill-down; `graph()` returns a compact node/link view.

---

## 6. Web dashboard — specification

### 6.1 Layout (wireframe)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ ACDF  ● Model: Qwen2.5-7B-Q4  Device: gpu  Expert: Python_v1  RAM 5.2GB     │
├───────────────────────────────┬──────────────────────────────────────────────┤
│ SEMANTIC KNOWLEDGE EXPLORER   │ SPECIALIZATION PIPELINE                      │
│ [Tree|Graph] [Rebuild index]  │ [1] Select domain      ✔                      │
│ filter: ___________________   │ [2] Identify features  ✔  (412 tokens)        │
│ root / Python / document      │ [3] Build expert       ✔  (2.9 MB)            │
│ ├ Python (6)  ◄click          ├──────────────────────────────────────────────┤
│ └ Rust (7)                    │ EXPERT RUNTIME  [Natural|Code|AST|Graph]      │
│ detail: terms, score, docs…   │ ┌──────────────────────────────────────────┐  │
│                               │ │ token stream / code / tree / graph      │  │
│                               │ └──────────────────────────────────────────┘  │
├───────────────────────────────┼──────────────────────────────────────────────┤
│ EXPERT REGISTRY               │ METRICS (sparkline)                          │
│ ☑ Python_v1   ready           │ Accuracy 92.1% │ Compression 0.2%*            │
│ ☐ Linux_v3    ready           │ Latency 41ms   │ Consistency 96%              │
│ ☐ Rust_v2     training        │ OOD refusal 89%                               │
│ [Compose selected]            ├──────────────────────────────────────────────┤
│                               │ EVENT LOG (live)                              │
├───────────────────────────────┴──────────────────────────────────────────────┤
│ LIVE PROGRESS: [████████░░░░] 120/200 optimizer steps                        │
├──────────────────────────────────────────────────────────────────────────────┤
│ RUNTIME SETTINGS: profile, model, device, datasets, LoRA, generation           │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 6.2 Panels and their sources

| Panel | Data | Endpoint / event |
|---|---|---|
| Status bar | model, device, active expert, RAM, uptime | `snapshot`, `metric` |
| Knowledge Explorer | tree, graph, breadcrumbs, node details | `knowledge_map`, `GET /api/index`, `GET /api/index/node/{id}`, `POST /api/index/rebuild` |
| Pipeline | 3 step states + progress | `stage` |
| Thinking mode + stream | tokens, AST/graph rendering | `token`, `result` |
| Expert registry | version, size, state, hits | `expert`, `GET /api/state` |
| Metrics | accuracy, compression, latency, consistency, OOD | `metric` |
| Event log | all events, deduplicated by id | `SSE /events` |

### 6.3 SSE event schema

```json
{ "id": 42, "ts": "2026-11-29T20:41:03Z", "type": "stage",
  "payload": { "step": 2, "name": "identify_features", "status": "done",
               "details": { "documents": 8, "top_terms": ["python", "function"] } } }
```

Types: `snapshot`, `knowledge_map`, `stage`, `token`, `expert`, `metric`, `error`, `log`, `result`.

Example `metric`:
```json
{ "type": "metric", "payload": { "accuracy": 0.921, "pass_at_1": 0.89,
  "compression_marginal": 0.002, "compression_total": 0.30,
  "ttft_ms": 38, "token_ms_p50": 41, "token_ms_p95": 58,
  "consistency": 0.96, "ood_refusal": 0.89 } }
```

### 6.4 Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | dashboard |
| GET | `/events` | SSE stream (snapshot + deltas) |
| GET | `/api/state` | full snapshot (fallback / debug) |
| GET | `/api/index` | knowledge tree, clusters, meta, compact graph |
| GET | `/api/index/node/{node_id}` | drill-down for one node |
| POST | `/api/index/rebuild` | force/coalesce a background index rebuild |
| GET | `/api/experts` | registry |
| POST | `/api/experts/select` | activate an expert |
| POST | `/api/experts/compose` | weighted merge |
| POST | `/api/experts/{id}/tune` | background training |
| POST | `/api/chat` | SSE token stream |
| POST | `/api/correct` | save correction and reindex |
| POST | `/api/settings` | apply runtime settings |
| POST | `/api/evaluate` | run benchmark, emit `metric` |
| POST | `/api/evaluate/stop` | stop after the current example |

### 6.5 Frontend details

- `EventSource('/events')` with automatic reconnect; snapshots are replayed by id dedupe.
- 200-event ring buffer on the server so deltas are not lost on reconnect.
- Explorer: linked **Tree** and **Graph** views, breadcrumbs, search filter, detail panel,
  zoom/pan on the SVG graph, all driven by real index nodes.
- Sparkline: `<canvas>` drawn from the last 60 latency values.
- No CDN, no npm — everything local and offline.

---

## 7. Metrics — operational definitions

| Metric | Definition |
|---|---|
| Accuracy | pass@1 on ACDF demo and full Magicoder datasets; keyword-overlap proxy against reference answers |
| Compression ratio | **marginal**: `(adapter bytes + index bytes) / foundation fp16 bytes`; also **total** `(Q4 + adapter) / fp16` |
| Latency | time-to-first-token + ms/token p50/p95, measured during streaming |
| Consistency | % of identical answers to the same prompt, 3 runs, temperature=0 |
| Relevance suppression | % of OOD questions receiving an explicit refusal (“outside my area of expertise”) |
| Memory | `mlx.get_active_memory()`, shown live in the status bar |

---

## 8. File structure

```
ACDF/
├── spec.md                 # original spec, translated to English
├── spec.ro.md              # original Romanian spec (historical source)
├── DESIGN.md               # this document
├── pyproject.toml
├── src/acdf/
│   ├── __init__.py
│   ├── config.py             # paths + model/profile constants
│   ├── events.py             # EventBus + ring buffer
│   ├── foundation.py         # mlx-lm, Q4 loading, embeddings
│   ├── index.py              # dynamic clustering, labels, fingerprint, drill-down
│   ├── experts.py            # registry, LoRA, merge, versions
│   ├── modes.py              # Natural/Code/AST/Graph formatters
│   ├── runtime.py            # orchestration, tuning, evaluation, progress
│   ├── improvement.py        # correction buffer + external training examples
│   └── server.py             # FastAPI + SSE + static files
├── web/
│   ├── index.html
│   ├── app.js
│   └── style.css
├── data/
│   ├── corpus/               # seed.json + train.jsonl (optional)
│   ├── index/
│   ├── adapters/
│   └── sessions/
├── scripts/
│   └── prepare_training_data.py
└── tests/
```

---

## 9. Accepted trade-offs

1. **“A few seconds”** means the expert *switch*, not training. Training runs in the
   background and takes minutes. The demo starts with 3 instant profiles; real adapters
   appear after `Tune`.
2. **“<20% resources”** is interpreted as **marginal memory per expert** (~0.2%), not
   the whole process. Total Q4+LoRA is ~30% of fp16; the dashboard shows both values.
3. If <20% **strictly on the total** were required, the only path would be variant B
   with a 1.5B student — rejected as not “the simplest”.
4. Index quality depends on the corpus; LLM-generated labels can be imperfect. The
   majority domain is used as a fallback, and the index is content-addressed so it can
   always be rebuilt.
5. SSE is sufficient; WebSocket would add complexity without benefit (no real-time
   bidirectional interaction).
6. No auth — the dashboard is bound to `127.0.0.1`.

## 9.1 Running

```bash
PYTHONPATH=src python3 -m acdf.server      # http://127.0.0.1:8000
PYTHONPATH=src python3 -m pytest -q tests  # model-free tests
```

Environment variables: `ACDF_MODEL_PATH`, `ACDF_MODEL_ID` (useful for a small smoke-test
model), `ACDF_FAKE_MODEL=1`, `ACDF_DEVICE`.

## 10. Implementation order

1. Foundation (Q4) + `EventBus` + SSE server + dashboard shell ▸ *something live immediately*
2. `SemanticIndex` + Knowledge Explorer with drill-down ▸ *real model-derived map*
3. `ExpertRegistry` + instant switch + demo LoRA artifacts
4. `/api/chat` streaming + Thinking Modes (Code/AST/Graph)
5. Live metrics + self-improvement + event log
6. Background tuning + composition + benchmarks
7. Device selector + long-run warmup fix + GUI progress bar

---

## 11. Verification status

| Criterion | Status |
|---|---|
| Starts from a Foundation Model, base unmodified | ✔ verified with Qwen2.5-0.5B-4bit |
| Active expert visible in < 1 s | ✔ verified (instant profile) |
| LoRA adapter switch without reloading the base | ✔ verified (including after `Tune`) |
| Real background LoRA training + progress events | ✔ verified |
| Weighted composition of two experts | ✔ verified with real adapters |
| Live dashboard events (`stage/token/metric/expert/error`) | ✔ verified in a browser |
| > 90% of 7B performance + < 20% resources | ⏳ 7B downloaded; run `/api/evaluate` with the default model |
| Out-of-domain refusal above 90% | ⏳ to calibrate after switching to 7B |
| Magicoder dataset downloaded locally (75,197 rows) | ✔ verified |
| GUI settings (model / steps / datasets) | ✔ API validated (`/api/settings`); UI checked on manual startup |
| Full Magicoder benchmark (75,197 / ~38k / ~4.7k) | ✔ all cases enumerated; background run with progress + stop validated |
| Profile `python-38k` (2 epochs, 4,784 steps, scale 2.0) | ✔ plan validated through `POST /api/settings` |
| GPU/CPU selector with background switching | ✔ verified with Qwen2.5-0.5B-4bit (GPU→CPU→GPU, generation + stream after each switch) |
| GUI progress bar (tune + evaluate) | ✔ `stage` events with `iteration/total` and `details.done/total` tested |
| Elapsed / remaining progress | ✔ `elapsed_s` / `eta_s` in tune + evaluate stage events, tested with a fixed start time |
| Quality score + benchmark report | ✔ weighted score, partial flag and saved `data/evaluations/*.json` tested without loading a model |
| Warmup `2e-4` under `mx.compile` | ✔ real 2-step training with validation each step, no `[eval]` error |
| Dynamic index from real embeddings | ✔ Qwen2.5-0.5B-4bit: 36 docs → 8 clusters in 2.6 s, LLM label pass + domain fallback |
| Node drill-down (tree + graph) | ✔ root → cluster → document breadcrumbs, 45 graph nodes / 44 links |
| Fingerprint-based live reindex | ✔ a saved correction changed the fingerprint and rebuilt the index in 2.5 s |
| Stable Metal context during benchmarks | ✔ one cached stream + one persistent generator thread; 200 generations on 0.5B and 10 on 7B Q4, no `Context leak detected` warning |

Checks already executed: `pytest` (19/19), `node --check web/app.js`, `compileall`,
full API imports, `/api/state`, `/api/settings` (including the 38K profile) and
`/api/evaluate` (background + stop) through TestClient/runtime, 7B/Q4 and Magicoder
files present, real adapter tuning and composition, plus the real-model index rebuild
and drill-down check above. The server is not left running; start it manually.
