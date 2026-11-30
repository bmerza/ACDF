"""Foundation Model: Q4 loading, embeddings and streaming generation.

Base weights are never modified. The only transformation is adding
zero-initialized LoRA layers, so adapters can be switched live without
reloading the multi-gigabyte base model.
"""

from __future__ import annotations

import asyncio
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

import mlx.core as mx
import numpy as np

from .config import LORA

MAX_EMBED_TOKENS = 160

# One shared, thread-unsafe stream per device. ``mlx-lm`` otherwise creates a
# fresh ThreadLocalStream for every generation thread, which churns Metal
# contexts during long benchmarks and can produce macOS warnings such as
# "Context leak detected, CoreAnalytics returned false".
_STREAM_CACHE: dict[str, object] = {}


def shared_stream(device_name: str) -> object:
    """Return the single reusable thread-safe stream for ``device_name``."""
    stream = _STREAM_CACHE.get(device_name)
    if stream is None:
        device = mx.gpu if device_name == "gpu" else mx.cpu
        stream = mx.new_thread_unsafe_stream(device)
        _STREAM_CACHE[device_name] = stream
    return stream


def set_compute_device(name: str) -> str:
    """Set the MLX device and reuse a stream usable from any thread.

    MLX binds regular streams to the thread that created them. A
    thread-unsafe stream lets loading, inference and training run in
    different threads without errors such as
    ``There is no Stream(gpu, N) in current thread``. Caching it avoids
    creating a new Metal context for every benchmark example.
    """
    if name == "gpu" and getattr(mx.metal, "is_available", lambda: False)():
        device = mx.gpu
        result = "gpu"
    else:
        device = mx.cpu
        result = "cpu"
    mx.set_default_device(device)
    mx.set_default_stream(shared_stream(result))
    return result


def active_compute_device() -> str:
    import mlx.core as mx

    device = mx.default_device()
    return str(getattr(device, "type", "cpu")).split(".")[-1].lower()


def flatten_params(obj, prefix: str = "") -> dict[str, mx.array]:
    """Flatten an MLX parameter tree into a dict with dotted keys."""
    flat: dict[str, mx.array] = {}
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (list, tuple)):
        items = enumerate(obj)
    else:
        flat[prefix] = obj
        return flat
    for key, value in items:
        name = f"{prefix}.{key}" if prefix else str(key)
        flat.update(flatten_params(value, name))
    return flat


class FakeFoundation:
    """Deterministic model for UI/SSE smoke tests, with no downloaded weights."""

    ready = True

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else Path("fake")
        self.loaded = True

    def load(self) -> None:
        self.loaded = True

    def load_adapter(self, path: str | Path | None) -> None:
        return None

    def chat_prompt(self, messages: list[dict[str, str]]) -> str:
        return "\n".join(f"<|{m['role']}|>\n{m['content']}" for m in messages)

    def embed(self, texts: list[str]) -> np.ndarray:
        dim = 64
        vectors = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                vectors[i, hash(word) % dim] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-9)

    async def stream(self, prompt: str, max_tokens: int, temperature: float = 0.0,
                     adapter_path: str | Path | None = None):
        answer = self.generate_sync(prompt, max_tokens=max_tokens)
        for i in range(0, len(answer), 12):
            await asyncio.sleep(0.03)
            yield "token", answer[i:i + 12]

    def generate_sync(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0) -> str:
        if "GROUP" in prompt:
            labels = ["Python", "Rust", "Kernel", "Embedded", "Math",
                      "Geometry", "Physics", "Language"]
            return "\n".join(f"GROUP {i}: {label}" for i, label in enumerate(labels))
        if "Pythagoras" in prompt:
            return "In a right triangle, the square of the hypotenuse equals the sum of the squares of the other two sides."
        if "capital" in prompt.lower() or "paella" in prompt.lower():
            return "This topic is outside my area of expertise."
        if "ownership" in prompt.lower():
            return "Ownership guarantees memory safety without a garbage collector."
        if "CFS" in prompt:
            return "CFS distributes CPU time among processes according to their tasks."
        if "ast" in prompt.lower():
            return "The ast module represents the syntax tree of Python code."
        if "Fibonacci" in prompt:
            return "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a"
        return "Demo answer generated by the temporary expert for the selected domain."

    def memory_mb(self) -> float:
        return 12.0


@dataclass
class _GenerationJob:
    """One generation request for the persistent worker thread."""

    prompt: str
    max_tokens: int
    temperature: float
    adapter_path: str | Path | None
    loop: asyncio.AbstractEventLoop
    bridge: asyncio.Queue


class FoundationModel:
    def __init__(self, path: Path, rank: int | None = None,
                 scale: float | None = None, dropout: float | None = None,
                 device: str = "gpu") -> None:
        self.path = Path(path)
        self.rank = int(rank) if rank is not None else LORA["rank"]
        self.scale = float(scale) if scale is not None else LORA["scale"]
        self.dropout = float(dropout) if dropout is not None else LORA["dropout"]
        self.device = device
        self.model = None
        self.tokenizer = None
        self.zero_weights: dict = {}
        self.loaded = False
        self._load_lock = threading.Lock()
        self._gen_queue: queue.Queue | None = None
        self._gen_thread: threading.Thread | None = None
        self._gen_lock = threading.Lock()

    def load(self) -> None:
        if self.loaded:
            return
        with self._load_lock:
            if self.loaded:
                return
            set_compute_device(self.device)
            from mlx_lm import load
            from mlx_lm.tuner.utils import linear_to_lora_layers

            self.model, self.tokenizer = load(str(self.path), lazy=False)
            # Freeze the base before conversion — otherwise these layers become
            # trainable and would be zero-initialized by load_adapter.
            self.model.freeze()
            linear_to_lora_layers(
                self.model,
                LORA["num_layers"],
                {
                    "rank": self.rank,
                    "scale": self.scale,
                    "dropout": self.dropout,
                },
            )
            self.zero_weights = {
                k: mx.zeros_like(v)
                for k, v in flatten_params(self.model.trainable_parameters()).items()
                if ".lora_" in k
            }
            self.model.load_weights(self.zero_weights, strict=False)
            self.loaded = True

    def _start_generation_worker(self) -> None:
        """Start one reusable thread for all generation requests.

        A new thread per request also creates a new ``ThreadLocalStream`` in
        ``mlx-lm``. Reusing a single thread and an explicit shared stream keeps
        the Metal context stable during long benchmarks.
        """
        with self._gen_lock:
            if self._gen_thread is not None and self._gen_thread.is_alive():
                return
            self._gen_queue = queue.Queue()
            work_queue = self._gen_queue

            def worker() -> None:
                from mlx_lm import stream_generate
                from mlx_lm.sample_utils import make_sampler

                actual = set_compute_device(self.device)
                stream = shared_stream(actual)
                while True:
                    job = work_queue.get()
                    if job is None:  # sentinel from close()
                        work_queue.task_done()
                        break
                    try:
                        self.load_adapter(job.adapter_path)
                        for response in stream_generate(
                            self.model,
                            self.tokenizer,
                            job.prompt,
                            max_tokens=job.max_tokens,
                            sampler=make_sampler(temp=job.temperature),
                            stream=stream,
                        ):
                            job.loop.call_soon_threadsafe(
                                job.bridge.put_nowait, ("token", response.text)
                            )
                    except Exception as exc:  # noqa: BLE001 — report in the dashboard
                        try:
                            job.loop.call_soon_threadsafe(
                                job.bridge.put_nowait, ("error", str(exc))
                            )
                        except RuntimeError:  # event loop already closed
                            pass
                    finally:
                        try:
                            job.loop.call_soon_threadsafe(
                                job.bridge.put_nowait, ("done", "")
                            )
                        except RuntimeError:  # event loop already closed
                            pass
                        work_queue.task_done()

            self._gen_thread = threading.Thread(
                target=worker, daemon=True, name="acdf-generate"
            )
            self._gen_thread.start()

    def close(self) -> None:
        """Stop the generation thread before this model instance is replaced."""
        with self._gen_lock:
            work_queue = self._gen_queue
            thread = self._gen_thread
            self._gen_queue = None
            self._gen_thread = None
        if work_queue is not None and thread is not None and thread.is_alive():
            work_queue.put(None)
            thread.join(timeout=2.0)

    @property
    def ready(self) -> bool:
        return self.loaded

    def load_adapter(self, path: str | Path | None) -> None:
        """Switch experts instantly (only a few MB of LoRA weights).

        Weights are loaded in the thread that will run inference, avoiding
        cross-thread MLX stream errors.
        """
        if not self.loaded:
            return
        if path is None:
            weights = {
                k: mx.zeros_like(v)
                for k, v in flatten_params(self.model.trainable_parameters()).items()
                if ".lora_" in k
            }
        else:
            weights = mx.load(str(path))
        self.model.load_weights(weights, strict=False)

    def chat_prompt(self, messages: list[dict[str, str]]) -> str:
        template = getattr(self.tokenizer, "apply_chat_template", None)
        if template is not None:
            try:
                return template(messages, tokenize=False, add_generation_prompt=True)
            except (TypeError, ValueError):
                pass
        parts = []
        for m in messages:
            parts.append(f"<|{m['role']}|>\n{m['content']}")
        return "\n".join(parts) + "\n<|assistant|>\n"

    def embed(self, texts: list[str]) -> np.ndarray:
        """Real embeddings from the base model's hidden states."""
        encoded = [self.tokenizer.encode(t)[:MAX_EMBED_TOKENS] for t in texts]
        if not encoded or not any(encoded):
            return np.zeros((len(texts), 1), dtype=np.float32)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0
        width = max(len(e) for e in encoded)
        ids = mx.array([[e[i] if i < len(e) else pad_id for i in range(width)] for e in encoded])
        mask = mx.array([[1.0 if i < len(e) else 0.0 for i in range(width)] for e in encoded])
        hidden = self.model.model(ids)
        summed = mx.sum(hidden * mask[..., None], axis=1)
        averaged = summed / mx.maximum(mx.sum(mask, axis=1)[..., None], 1.0)
        vectors = np.asarray(averaged, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-9)

    async def stream(
        self, prompt: str, max_tokens: int, temperature: float = 0.0,
        adapter_path: str | Path | None = None,
    ) -> AsyncIterator[tuple[str, str]]:
        """Stream tokens without blocking the FastAPI event loop."""
        loop = asyncio.get_running_loop()
        bridge: asyncio.Queue = asyncio.Queue()
        self._start_generation_worker()
        assert self._gen_queue is not None
        self._gen_queue.put(
            _GenerationJob(prompt, max_tokens, temperature, adapter_path, loop, bridge)
        )
        while True:
            kind, text = await bridge.get()
            if kind == "done":
                break
            yield kind, text

    def generate_sync(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0) -> str:
        actual = set_compute_device(self.device)
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        return generate(
            self.model,
            self.tokenizer,
            prompt,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=temperature),
            stream=shared_stream(actual),
            verbose=False,
        )

    def memory_mb(self) -> float:
        getter = getattr(mx, "get_active_memory", None)
        if getter is None:
            return 0.0
        return float(getter()) / (1024**2)
