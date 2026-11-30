import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
WEB = ROOT / "web"
EVALUATIONS_DIR = DATA / "evaluations"  # saved benchmark reports (JSON)

# Models selectable in the dashboard. The default stays 7B-Q4 on M4/16GB.
MODELS = {
    "qwen2.5-7b-4bit": {
        "label": "Qwen2.5 7B Q4 (default)",
        "id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "path": str(DATA / "models" / "qwen2.5-7b-4bit"),
        "params": 7_000_000_000,
    },
    "qwen2.5-0.5b-4bit": {
        "label": "Qwen2.5 0.5B Q4 (fast)",
        "id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "path": str(DATA / "models" / "qwen2.5-0.5b-4bit"),
        "params": 500_000_000,
    },
    "fake": {
        "label": "Fake demo (no weights)",
        "id": "fake-determinist",
        "path": "fake",
        "params": 1,
    },
}
_env_model_path = os.getenv("ACDF_MODEL_PATH")
if _env_model_path:  # keep compatibility with the earlier smoke test
    MODELS["custom"] = {
        "label": "Custom (ACDF_MODEL_PATH)",
        "id": os.getenv("ACDF_MODEL_ID", _env_model_path),
        "path": _env_model_path,
    }
DEFAULT_MODEL = os.getenv(
    "ACDF_MODEL_KEY", "custom" if _env_model_path else "qwen2.5-7b-4bit"
)
if os.getenv("ACDF_FAKE_MODEL", "0") == "1":
    DEFAULT_MODEL = "fake"

MODEL_PATH = Path(MODELS[DEFAULT_MODEL]["path"])
MODEL_ID = MODELS[DEFAULT_MODEL]["id"]
FAKE_MODEL = DEFAULT_MODEL == "fake"

INDEX_PATH = DATA / "index" / "index.json"
EMBEDDINGS_PATH = DATA / "index" / "embeddings.npy"
CORPUS_PATH = DATA / "corpus" / "seed.json"
TRAIN_PATH = DATA / "corpus" / "train.jsonl"
MAGICODER_PATH = DATA / "datasets" / "magicoder-oss-instruct-75k.jsonl"
REGISTRY_PATH = DATA / "adapters" / "registry.json"
ERRORS_PATH = DATA / "sessions" / "errors.jsonl"

ADAPTERS_DIR = DATA / "adapters"
SEED_DOMAINS = ("Python", "LinuxKernel", "Rust")
ALL_DOMAINS = (
    "Programming",
    "Python",
    "Rust",
    "C++",
    "LinuxKernel",
    "OperatingSystems",
    "EmbeddedSystems",
    "Mathematics",
    "Geometry",
    "Physics",
    "Language",
)

LANG_TO_DOMAIN = {
    "python": "Python",
    "rust": "Rust",
    "c": "C++",
    "cpp": "C++",
    "c++": "C++",
    "shell": "LinuxKernel",
    "java": "Programming",
    "javascript": "Programming",
    "typescript": "Programming",
    "go": "Programming",
    "php": "Programming",
    "swift": "Programming",
    "csharp": "Programming",
    "c#": "Programming",
}

# Training sources; each path is optional.
TRAIN_SOURCES = {
    "seed+magicoder": ("seed", MAGICODER_PATH),
    "seed": ("seed",),
    "magicoder": (MAGICODER_PATH,),
    "magicoder-all": ("magicoder-all",),
    "magicoder-python-all": ("magicoder-python-all",),
    "custom": (TRAIN_PATH,),
}
TRAIN_SOURCE_LABELS = {
    "seed+magicoder": "Seed + Magicoder (32)",
    "seed": "seed.json only (6)",
    "magicoder": "Magicoder (32 per domain)",
    "magicoder-all": "Magicoder ALL (~75k)",
    "magicoder-python-all": "Magicoder Python 38K (ALL)",
    "custom": "train.jsonl (custom)",
}
DEFAULT_TRAIN_SOURCE = os.getenv("ACDF_TRAIN_SOURCE", "seed+magicoder")

MAGICODER_PYTHON_COUNT = 38_284
DATASET_SIZES = {
    "seed+magicoder": 38,
    "seed": 6,
    "magicoder": 32,
    "magicoder-all": 75_197,
    "magicoder-python-all": MAGICODER_PYTHON_COUNT,
    "custom": 32,
}

EVAL_DATASETS = {
    "acdf-demo": "ACDF demo (5 + 2 OOD)",
    "magicoder-local": "Magicoder local — ALL (75,197)",
    "magicoder-python": "Magicoder Python — ALL (~38k)",
    "magicoder-rust": "Magicoder Rust — ALL (~4.7k)",
    "magicoder-sample": "Magicoder quick sample (8 examples)",
}
DEFAULT_EVAL_DATASET = os.getenv("ACDF_EVAL_DATASET", "acdf-demo")

# LoRA adapter configuration. mlx-lm uses `scale` = alpha / rank.
LORA = {
    "rank": 8,
    "alpha": 128,
    "scale": 16.0,  # derived: alpha / rank
    "dropout": 0.0,
    "num_layers": 4,
}
TRAIN = {
    "iters": 4,
    "epochs": 0,  # 0 = use `iters` directly; >0 = derive iters from N / effective batch
    "batch_size": 1,
    "grad_accumulation_steps": 1,
    "max_seq_length": 192,
    "learning_rate": 1e-5,
    "warmup_ratio": 0.0,
    "eval_every": 1000,
    "val_batches": 1,
}

# Profiles selectable in the GUI. `python-38k` follows the QLoRA recommendation:
# 2 epochs over 38,284 examples, effective batch 16, lr 2e-4, r64/alpha128,
# dropout 0.05, 3% warmup, validation every 200 optimizer steps.
TRAIN_PROFILES = {
    "demo": {
        "label": "Quick demo (4 steps)",
        "train_dataset": "seed+magicoder",
        "epochs": 0,
        "iters": 4,
        "batch_size": 1,
        "grad_accumulation_steps": 1,
        "max_seq_length": 192,
        "learning_rate": 1e-5,
        "lora_rank": 8,
        "lora_alpha": 128,
        "lora_dropout": 0.0,
        "warmup_ratio": 0.0,
        "eval_every": 1000,
    },
    "python-38k": {
        "label": "Python 38K — 2 epochs (QLoRA)",
        "train_dataset": "magicoder-python-all",
        "epochs": 2,
        "iters": 4784,  # recomputed from N // (batch_size * grad_accum)
        "batch_size": 4,
        "grad_accumulation_steps": 4,
        "max_seq_length": 192,
        "learning_rate": 2e-4,
        "lora_rank": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
        "warmup_ratio": 0.03,
        "eval_every": 200,
    },
}
DEFAULT_TRAIN_PROFILE = os.getenv("ACDF_TRAIN_PROFILE", "demo")

DEVICES = {
    "gpu": "GPU / Metal (fast, default)",
    "cpu": "CPU (slower fallback)",
}
DEFAULT_DEVICE = os.getenv("ACDF_DEVICE", "gpu")
if DEFAULT_DEVICE not in DEVICES:
    DEFAULT_DEVICE = "gpu"

GENERATION = {"temperature": 0.2, "max_tokens": 160}
MAX_TOKENS = GENERATION["max_tokens"]
SSE_HISTORY = 200
HOST = "127.0.0.1"
PORT = 8000
