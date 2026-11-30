# ACDF — Adaptive Cognitive Distillation Framework

Local prototype that turns a frozen foundation model into a set of small, switchable **LoRA experts**, with a live web dashboard for the whole process.

> Runs on Apple Silicon with MLX. No cloud, no CUDA/PyTorch, no npm build step.

![ACDF dashboard overview](docs/screenshots/dashboard-01-overview.png)

## What it does

ACDF explores a simple idea from the project spec: keep a **read-only Q4 foundation model** in memory, then activate lightweight domain adapters on demand instead of loading a separate large model per task.

The prototype currently includes:

- **Foundation model on MLX** — Qwen2.5 7B/0.5B 4-bit, or a fake model for UI/API smoke tests.
- **Expert registry** — instant domain profiles, background LoRA tuning, versioned adapters, weighted composition.
- **Semantic Knowledge Explorer** — model-derived clusters, labels, fingerprint invalidation, tree/graph drill-down.
- **Real-time dashboard** — SSE events for pipeline stages, tokens, metrics, logs, and progress.
- **Evaluation** — ACDF demo / Magicoder benchmarks, quality score, elapsed/remaining time, JSON report files.
- **Self-improvement loop** — user corrections go into a buffer, can trigger tuning, and refresh the semantic index.

## Screenshots

| Knowledge Explorer | Runtime / Settings |
|---|---|
| ![Semantic Knowledge Explorer](docs/screenshots/dashboard-02-explorer.png) | ![Runtime settings and controls](docs/screenshots/dashboard-03-runtime.png) |

| Benchmark / Metrics | Live Progress |
|---|---|
| ![Benchmark and metrics](docs/screenshots/dashboard-04-benchmark.png) | ![Live progress with elapsed and ETA](docs/screenshots/dashboard-05-progress.png) |

> Screenshot filenames were normalized for GitHub; captions are based on the dashboard areas they were captured from. If you want, I can retake/rename them after a visual pass.

## Quick start

```bash
cd /Users/bmerza/Downloads/ACDF
PYTHONPATH=src python3 -m acdf.server
# open http://127.0.0.1:8000
```

The dashboard binds to localhost and serves the API, SSE stream, and static frontend from the same FastAPI process.

### Useful modes

```bash
# Fast UI/API smoke test, no model weights
ACDF_FAKE_MODEL=1 PYTHONPATH=src python3 -m acdf.server

# Small real MLX smoke test
ACDF_MODEL_PATH=data/models/qwen2.5-0.5b-4bit \
ACDF_MODEL_ID=mlx-community/Qwen2.5-0.5B-Instruct-4bit \
PYTHONPATH=src python3 -m acdf.server

# Tests (no large model load)
PYTHONPATH=src python3 -m pytest -q tests
```

## How the prototype works

```text
Browser dashboard
    │  SSE /events + REST API
    ▼
FastAPI server + EventBus
    ▼
ACDF Runtime
    ├── FoundationModel (MLX, read-only Q4)
    ├── SemanticIndex (embeddings → KMeans → labels → drill-down)
    ├── ExpertRegistry (profiles, LoRA adapters, composition)
    ├── Evaluator (benchmarks, quality score, reports)
    └── ImprovementBuffer (corrections → tuning / reindex)
```

### Runtime flow

1. **Select a domain** — activates an instant expert profile or loads an existing adapter.
2. **Identify competence** — the semantic index exposes relevant clusters/documents for the domain.
3. **Build/use expert** — chat runs through the active adapter and selected thinking mode.
4. **Evaluate** — benchmarks report accuracy, consistency, OOD refusal, quality score, and timings.
5. **Improve** — corrections can be saved, trigger tuning, and invalidate/rebuild the semantic index.

## Dashboard features

### Semantic Knowledge Explorer

- Built from **real model embeddings**, not a hand-authored mock-up.
- Clusters documents with KMeans; labels are generated with LLM/domain fallback.
- Uses a **content fingerprint** so corpus/model/correction changes invalidate the cache.
- Supports **Tree** and **Graph** views with breadcrumbs and node details.
- Rebuilds in background and publishes `knowledge_map` / `stage` events.

### Expert Runtime

- Token streaming chat over SSE.
- Thinking modes: **Natural**, **Code**, **AST**, **Graph**.
- Active expert, device, memory, and uptime visible in the status bar.

### Expert Registry

- Instant profiles: `Python`, `LinuxKernel`, `Rust`.
- **Tune** runs background LoRA training and emits progress events.
- **Compose** merges selected adapters with weighted LoRA delta merge:

```text
A' = [w1*A1; w2*A2; ...]
B' = [B1, B2, ...]
B'*A' = Σ wi * Bi*Ai
```

### Evaluation & Live Progress

- Benchmarks: `acdf-demo`, `magicoder-sample`, `magicoder-local`, `magicoder-python`, `magicoder-rust`.
- Live progress bar shows `done/total`, elapsed time, and ETA.
- Quality score:

```text
quality = 0.6 × accuracy + 0.2 × consistency + 0.2 × out-of-domain refusal
```

- Stopped runs are marked `partial` and scored from accuracy only.
- Each run writes a JSON report to `data/evaluations/`.

## Runtime settings

The GUI can change runtime behavior without restarting the server:

| Setting | Notes |
|---|---|
| Model | `Qwen2.5 7B Q4`, `Qwen2.5 0.5B Q4`, `Fake demo`. Model changes rebuild index and reset incompatible adapters. |
| Device | `GPU / Metal` or `CPU`. Device switches reload the model in background and keep index/adapters. |
| Training profile | `Quick demo` or `Python 38K — 2 epochs (QLoRA)`. |
| Training dataset | Seed, Magicoder subsets/all, or custom `train.jsonl`. |
| Evaluation dataset | Demo/sample or full Magicoder runs. |
| LoRA/training | epochs, optimizer steps, micro batch, grad accumulation, seq len, lr, rank, alpha, dropout, warmup, eval every. |
| Generation | temperature and max tokens. |

## Generated files

| Path | Purpose | Keep / Delete |
|---|---|---|
| `data/adapters/*.safetensors` | Trained LoRA weights. | Keep good adapters; delete old ones to save space. |
| `data/adapters/registry.json` | Expert registry metadata. | Keep with adapters. |
| `data/index/index.json`, `data/index/embeddings.npy` | Derived semantic index cache. | Safe to delete; rebuilt automatically. |
| `data/sessions/errors.jsonl` | User corrections / self-improvement buffer. | Keep to preserve learning; clear to reset. |
| `data/evaluations/*.json` | Benchmark reports with per-case details. | Keep for comparison/audit; safe to archive/delete. |
| `data/datasets/*` | Downloaded training/eval datasets. | Keep for reproducibility. |
| `data/models/*` | Base model weights. | Keep; do not modify. |

## Project layout

```text
ACDF/
├── src/acdf/              # runtime, server, index, experts, evaluation, modes
├── web/                   # vanilla dashboard (HTML/CSS/JS)
├── data/                  # corpus, adapters, index cache, evaluations, sessions
├── docs/                  # GitHub-ready docs, specs, screenshots
├── scripts/               # data preparation helpers
├── tests/                 # smoke tests
├── README.md              # project overview (publish-ready)
├── DESIGN.md              # detailed design decisions and verification log
├── spec.md                # English spec (source)
└── spec.ro.md             # original Romanian spec (source)
```

## Documentation

- [Architecture overview](docs/ARCHITECTURE.md)
- [Detailed design log](DESIGN.md)
- [Project spec — English](docs/SPEC.md)
- [Project spec — Romanian original](docs/SPEC.ro.md)

## Status

This is a **local research/prototype**. Core flows are implemented and smoke-tested, but large-model quality/latency claims should be validated on the target hardware with the intended model and dataset.

Recent local checks: `pytest` (19 passed), `node --check web/app.js`, `python3 -m compileall -q src/acdf tests scripts`.

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE).

Note: downloaded models/datasets keep their own upstream licenses; check them before redistributing artifacts.
