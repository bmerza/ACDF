# ACDF Architecture

This document is the GitHub-friendly architecture summary. For implementation history and verification details, see [`../DESIGN.md`](../DESIGN.md).

## Goal

Build a local prototype where a frozen foundation model can activate small domain experts quickly, while exposing the full pipeline in a real-time web dashboard.

## High-level design

```text
┌──────────────────────────────────────────────────────────────┐
│ Browser Dashboard (vanilla HTML/CSS/JS)                     │
│ Explorer · Pipeline · Chat · Registry · Metrics · Progress  │
└──────────────────────────────┬───────────────────────────────┘
                               │ SSE + REST
┌──────────────────────────────▼───────────────────────────────┐
│ FastAPI server                                               │
│ /events, /api/state, /api/chat, /api/settings, ...          │
└──────────────────────────────┬───────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────┐
│ Runtime                                                      │
│ orchestration, background tasks, settings, event publishing  │
└───────┬──────────┬──────────┬──────────┬──────────┬──────────┘
        │          │          │          │          │
   Foundation  Semantic    Expert     Evaluator  Improvement
    Model       Index     Registry                  Buffer
   (MLX Q4)   (embeddings (LoRA      (benchmarks  (corrections)
               + clusters  adapters,  + reports)
               + labels)   compose)
```

## Core components

### Foundation model

- Runs locally through `mlx-lm`.
- Base weights remain read-only.
- Supports model switching and GPU/CPU device switching in background.
- Uses a cached MLX stream and persistent generation worker to avoid per-request Metal context churn.

### Semantic index

- Collects seed docs and saved corrections.
- Computes embeddings from the foundation model hidden states.
- Clusters with KMeans and generates human-readable labels.
- Stores a fingerprint so stale caches are rebuilt automatically.
- Exposes drill-down nodes for root/cluster/document navigation.

### Expert registry

- Instant domain profiles for quick activation.
- Background LoRA tuning creates real adapter files.
- Adapters are versioned and selectable.
- Composition merges multiple adapters via weighted LoRA delta concatenation.

### Evaluation

- Runs ACDF demo and Magicoder datasets.
- Publishes live progress, elapsed time, and ETA.
- Computes a quality score:

```text
quality = 0.6 * accuracy + 0.2 * consistency + 0.2 * ood_refusal
```

- Saves full JSON reports under `data/evaluations/`.

### Dashboard

- No React/npm build; served as static files by FastAPI.
- Uses SSE for live updates: snapshot, stage, token, metric, expert, log, error, knowledge map.
- Panels: Knowledge Explorer, Pipeline, Expert Runtime, Registry, Metrics, Live Progress, Runtime Settings, Event Log.

## Key API surface

| Endpoint | Purpose |
|---|---|
| `GET /events` | SSE snapshot + live deltas |
| `GET /api/state` | Full runtime state |
| `GET /api/index` | Semantic index tree/graph/meta |
| `GET /api/index/node/{id}` | Drill-down node details |
| `POST /api/index/rebuild` | Force background reindex |
| `POST /api/chat` | Streaming chat |
| `POST /api/experts/select` | Activate expert |
| `POST /api/experts/{id}/tune` | Background LoRA tuning |
| `POST /api/experts/compose` | Weighted adapter composition |
| `POST /api/correct` | Save correction and reindex |
| `POST /api/settings` | Apply runtime settings |
| `POST /api/evaluate` | Run benchmark |
| `POST /api/evaluate/stop` | Stop benchmark after current case |

## Data and artifacts

| Path | Description |
|---|---|
| `data/corpus/seed.json` | Seed knowledge/documents |
| `data/index/` | Derived index cache and embeddings |
| `data/adapters/` | LoRA adapters and registry |
| `data/sessions/errors.jsonl` | Correction buffer |
| `data/evaluations/` | Benchmark reports |
| `data/datasets/` | Local datasets (e.g., Magicoder) |
| `data/models/` | Local MLX model weights |

## Trade-offs

- **“Expert in a few seconds”** means instant activation/switch; real LoRA training is background work.
- **Compression** is reported as marginal and total ratios; the dashboard should make both visible.
- **Semantic labels** are model-assisted and can be imperfect; fingerprint rebuild keeps the map inspectable.
- **SSE** is enough for one-way live updates; WebSocket would add unnecessary complexity.
- **Local-only** prototype: no auth hardening beyond localhost assumptions.