"""Orchestrator: connects the model, index, experts, modes and evaluator."""

from __future__ import annotations

import asyncio
import gc
import time
from pathlib import Path
from types import SimpleNamespace

from . import modes
from .config import (
    ADAPTERS_DIR,
    DATASET_SIZES,
    DEFAULT_DEVICE,
    DEFAULT_EVAL_DATASET,
    DEFAULT_MODEL,
    DEFAULT_TRAIN_PROFILE,
    DEFAULT_TRAIN_SOURCE,
    DEVICES,
    EMBEDDINGS_PATH,
    EVAL_DATASETS,
    GENERATION,
    INDEX_PATH,
    LORA,
    MAGICODER_PATH,
    MODELS,
    REGISTRY_PATH,
    TRAIN,
    TRAIN_PROFILES,
    TRAIN_SOURCES,
    TRAIN_SOURCE_LABELS,
)
from .evaluation import Evaluator, human_duration
from .events import EventBus
from .experts import ExpertRegistry
from .foundation import active_compute_device, set_compute_device, FakeFoundation, FoundationModel
from .improvement import ImprovementBuffer, external_examples
from .index import SemanticIndex

SETTING_RANGES = {
    "iters": (1, 20_000, int),
    "epochs": (0, 20, int),
    "batch_size": (1, 16, int),
    "grad_accumulation_steps": (1, 16, int),
    "max_seq_length": (64, 1024, int),
    "learning_rate": (1e-6, 1e-3, float),
    "lora_rank": (4, 128, int),
    "lora_alpha": (1, 512, int),
    "lora_dropout": (0.0, 0.3, float),
    "warmup_ratio": (0.0, 0.2, float),
    "eval_every": (10, 1000, int),
    "temperature": (0.0, 1.0, float),
    "max_tokens": (16, 512, int),
}
RELOAD_KEYS = {"lora_rank", "lora_alpha", "lora_dropout"}


def make_lr_schedule(base_lr: float, total_steps: int, warmup_ratio: float):
    """LoRA scheduler compatible with ``mx.compile``.

    ``mlx-lm`` runs ``optimizer.update`` inside a compiled function. Any
    ``float(step)`` / ``step.item()`` in the scheduler forces an ``eval``
    during the transformation and raises
    ``Attempting to eval an array during function transformations``. We keep
    everything in MX operations and use only Python constants in the closure.
    """
    import mlx.core as mx

    warmup_steps = max(0, int(total_steps * float(warmup_ratio)))
    if warmup_steps == 0:
        return lambda step: mx.array(float(base_lr), dtype=mx.float32)

    def schedule(step):
        current = step.astype(mx.float32) + 1.0
        return (mx.array(float(base_lr), dtype=mx.float32)
                * mx.minimum(current / float(warmup_steps), 1.0))

    return schedule


class _TrainingCallback:
    def __init__(self, bus: EventBus, grad_accum: int = 1, total_steps: int = 0,
                 started_at: float | None = None) -> None:
        self.bus = bus
        self.grad_accum = max(1, grad_accum)
        self.total_steps = total_steps
        self.started_at = time.monotonic() if started_at is None else started_at

    def on_train_loss_report(self, info: dict) -> None:
        micro = int(info.get("iteration") or 0)
        done = max(1, round(micro / self.grad_accum))
        elapsed = time.monotonic() - self.started_at
        remaining = max(0, self.total_steps - done)
        eta = elapsed * remaining / done
        self.bus.publish_threadsafe(
            "stage",
            {"step": 3, "name": "tune", "status": "progress",
             "iteration": done, "total": self.total_steps, "micro_iteration": micro,
             "loss": info.get("train_loss"), "learning_rate": info.get("learning_rate"),
             "elapsed_s": round(elapsed, 1), "eta_s": round(eta, 1)},
        )

    def on_val_loss_report(self, info: dict) -> None:
        self.bus.publish_threadsafe(
            "log", {"message": f"validation loss={info.get('val_loss'):.4f}"}
        )


class Runtime:
    def __init__(self) -> None:
        self.bus = EventBus()
        self.model_key = DEFAULT_MODEL
        base_profile = TRAIN_PROFILES.get(DEFAULT_TRAIN_PROFILE, TRAIN_PROFILES["demo"])
        self.settings = {
            "profile": DEFAULT_TRAIN_PROFILE if DEFAULT_TRAIN_PROFILE in TRAIN_PROFILES else "demo",
            "device": DEFAULT_DEVICE,
            "iters": base_profile["iters"],
            "epochs": base_profile["epochs"],
            "batch_size": base_profile["batch_size"],
            "grad_accumulation_steps": base_profile["grad_accumulation_steps"],
            "max_seq_length": base_profile["max_seq_length"],
            "learning_rate": base_profile["learning_rate"],
            "lora_rank": base_profile["lora_rank"],
            "lora_alpha": base_profile["lora_alpha"],
            "lora_dropout": base_profile["lora_dropout"],
            "warmup_ratio": base_profile["warmup_ratio"],
            "eval_every": base_profile["eval_every"],
            "temperature": GENERATION["temperature"],
            "max_tokens": GENERATION["max_tokens"],
            "train_dataset": base_profile["train_dataset"] or DEFAULT_TRAIN_SOURCE,
            "eval_dataset": DEFAULT_EVAL_DATASET,
        }
        self.foundation = self._new_foundation(self.model_key)
        self.index = SemanticIndex(self.foundation)
        self.registry = ExpertRegistry()
        self.improvement = ImprovementBuffer()
        self.evaluator = Evaluator(self)
        self.active = None
        self.mode = "Natural"
        self.latencies: list[float] = []
        self.ttft: list[float] = []
        self.scores: dict = {}
        self.pipeline: dict = {str(i): {"status": "idle"} for i in (1, 2, 3)}
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()
        self._switching = False
        self._eval_task: asyncio.Task | None = None
        self._eval_cancel = False
        self._tuning = False
        self._index_task: asyncio.Task | None = None
        self._index_dirty = False
        self.index_rebuilding = False
        self.started_at = time.time()

    # ---------- model / settings ----------

    def _new_foundation(self, key: str):
        spec = MODELS.get(key)
        if spec is None:
            raise ValueError(f"Unknown model: {key}")
        if key == "fake":
            return FakeFoundation(Path(spec["path"]))
        return FoundationModel(
            Path(spec["path"]),
            rank=self.settings["lora_rank"],
            scale=self.lora_scale,
            dropout=self.settings["lora_dropout"],
            device=self.settings["device"],
        )

    @property
    def model_path(self) -> Path:
        return Path(MODELS[self.model_key]["path"])

    @property
    def model_id(self) -> str:
        return str(MODELS[self.model_key]["id"])

    @property
    def model_spec(self) -> dict:
        return MODELS[self.model_key]

    @property
    def lora_scale(self) -> float:
        """mlx-lm ``scale`` = alpha / rank (equivalent to PEFT LoRA alpha)."""
        return float(self.settings["lora_alpha"]) / max(1, int(self.settings["lora_rank"]))

    @property
    def effective_batch(self) -> int:
        return int(self.settings["batch_size"]) * int(self.settings["grad_accumulation_steps"])

    def train_plan(self, domain: str | None = None) -> dict:
        """Estimate steps per epoch and final optimizer steps for current settings."""
        source = self.settings["train_dataset"]
        count = DATASET_SIZES.get(source, 32)
        if source in ("seed", "seed+magicoder") and domain:
            seed_count = min(6, len(self.index.docs_for(domain)))
            count = seed_count + (32 if source == "seed+magicoder" else 0)
            count += self.improvement.count(domain)
        micro_per_epoch = max(1, count // int(self.settings["batch_size"]))
        steps_per_epoch = max(1, micro_per_epoch // int(self.settings["grad_accumulation_steps"]))
        epochs = int(self.settings["epochs"])
        iters = epochs * steps_per_epoch if epochs > 0 else int(self.settings["iters"])
        return {
            "source": source,
            "examples": count,
            "effective_batch": self.effective_batch,
            "steps_per_epoch": steps_per_epoch,
            "epochs": epochs or round(iters / steps_per_epoch, 2),
            "iters": iters,  # optimizer steps (the value shown to the user)
            "micro_iters": iters * int(self.settings["grad_accumulation_steps"]),
        }

    @property
    def eval_running(self) -> bool:
        return bool(self._eval_task and not self._eval_task.done())

    @property
    def eval_cancelled(self) -> bool:
        return self._eval_cancel

    async def update_settings(self, patch: dict) -> dict:
        applied: dict = {}
        reload_model = False
        device_changed = False
        effective = dict(patch)

        if "profile" in patch:
            name = str(patch["profile"])
            if name not in TRAIN_PROFILES:
                raise ValueError(f"Unknown profile: {name}")
            preset = dict(TRAIN_PROFILES[name])
            preset.pop("label", None)
            preset.update(effective)  # explicit overrides in the patch take precedence
            effective = preset
            self.settings["profile"] = name
            applied["profile"] = name

        if "model" in effective:
            key = str(effective["model"])
            if key not in MODELS:
                raise ValueError(f"Unknown model: {key}")
            if key != self.model_key:
                self.model_key = key
                reload_model = True
            applied["model"] = key
        for key, (low, high, cast) in SETTING_RANGES.items():
            if key not in effective:
                continue
            try:
                value = cast(effective[key])
            except (TypeError, ValueError):
                raise ValueError(f"Invalid value for {key}: {effective[key]}")
            if not low <= value <= high:
                raise ValueError(f"{key} must be between {low} and {high}")
            if key in RELOAD_KEYS and value != self.settings[key]:
                reload_model = True  # existing LoRA layers have a different shape/scale
            self.settings[key] = value
            applied[key] = value
        for key, allowed in (("train_dataset", TRAIN_SOURCES), ("eval_dataset", EVAL_DATASETS),
                             ("device", DEVICES)):
            if key not in effective:
                continue
            value = str(effective[key])
            if value not in allowed:
                raise ValueError(f"{key} unknown: {value}")
            if key == "device":
                import mlx.core as mx
                if value == "gpu" and not getattr(mx.metal, "is_available", lambda: False)():
                    await self.bus.publish(
                        "log", {"message": "GPU unavailable; falling back to CPU (cpu)"}
                    )
                    value = "cpu"
                device_changed = value != self.settings["device"]
                if device_changed and (self.eval_running or self._tuning):
                    raise ValueError("Change device only when no training/benchmark is running")
            self.settings[key] = value
            applied[key] = value

        plan = self.train_plan(self.active.domain if self.active else None)
        if self.settings["epochs"] > 0 and plan["iters"] != self.settings["iters"]:
            self.settings["iters"] = plan["iters"]
            applied["iters"] = plan["iters"]
        applied["plan"] = plan
        await self.bus.publish(
            "log",
            {"message": f"settings updated: {', '.join(k for k in applied if k != 'plan') or '—'} · "
                        f"plan {plan['examples']} examples · batch {plan['effective_batch']} · "
                        f"{plan['steps_per_epoch']} steps/epoch · {plan['iters']} optimizer steps"},
        )
        if reload_model:
            if not self._switching:
                task = asyncio.create_task(self._switch_model())
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
            return {"applied": applied, "reloading": True, "settings": dict(self.settings)}
        if device_changed:
            if not self._switching:
                task = asyncio.create_task(self._switch_device())
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
            return {"applied": applied, "reloading": "device", "settings": dict(self.settings)}
        await self.bus.publish("snapshot", self.state())
        return {"applied": applied, "reloading": False, "settings": dict(self.settings)}

    async def _switch_model(self) -> None:
        """Switch the base model without restarting; the index and adapters are reset."""
        if self._switching:
            return
        self._switching = True
        async with self._lock:
            try:
                key = self.model_key
                spec = MODELS[key]
                await self.bus.publish("log", {"message": f"Switching model → {spec['id']}"})
                self._pipeline(1, "loading", "foundation model")
                foundation = self._new_foundation(key)
                await asyncio.to_thread(foundation.load)
                if not foundation.ready:
                    raise RuntimeError("Model failed to load")
                actual = set_compute_device(self.settings["device"])
                if actual != self.settings["device"]:
                    await self.bus.publish(
                        "log", {"message": f"GPU unavailable; falling back to CPU ({actual})"}
                    )
                    self.settings["device"] = actual
                    foundation.device = actual
                getattr(self.foundation, "close", lambda: None)()
                self.foundation = foundation
                gc.collect()
                try:
                    import mlx.core as mx
                    if hasattr(mx, "clear_cache"):
                        mx.clear_cache()
                except ImportError:
                    pass
                self._pipeline(1, "done", "foundation model")

                self._pipeline(2, "loading", "semantic index")
                INDEX_PATH.unlink(missing_ok=True)
                EMBEDDINGS_PATH.unlink(missing_ok=True)
                self.index = SemanticIndex(self.foundation)
                await asyncio.to_thread(self.index.load_or_build)
                await self._publish_index()
                self._pipeline(2, "done", "semantic index")

                # Adapters trained for the old model have a different architecture.
                REGISTRY_PATH.unlink(missing_ok=True)
                for old_adapter in ADAPTERS_DIR.glob("*.safetensors"):
                    old_adapter.unlink(missing_ok=True)
                self.registry = ExpertRegistry()
                experts = await asyncio.to_thread(self.registry.load)
                self.active = experts[0] if experts else None
                self._pipeline(3, "done", "expert registry")
                await self.bus.publish("expert", {"list": self.registry.as_list(),
                                                  "active": self.active.to_dict() if self.active else None})
                await self.bus.publish(
                    "log",
                    {"message": "Model changed: index rebuilt, old adapters disabled."},
                )
                await self.bus.publish("snapshot", self.state())
            except Exception as exc:  # noqa: BLE001
                await self.bus.publish("error", {"message": f"Model switch failed: {exc}"})
            finally:
                self._switching = False

    async def _switch_device(self) -> None:
        """Reload the base on a new device without losing the index or adapters."""
        if self._switching:
            return
        self._switching = True
        async with self._lock:
            try:
                requested = self.settings["device"]
                await self.bus.publish(
                    "log", {"message": f"Switching device → {requested}; reloading model…"}
                )
                foundation = self._new_foundation(self.model_key)
                await asyncio.to_thread(foundation.load)
                if not foundation.ready:
                    raise RuntimeError("Model failed to load on the new device")
                actual = set_compute_device(requested)
                if actual != requested:
                    await self.bus.publish(
                        "log", {"message": f"GPU unavailable; falling back to CPU ({actual})"}
                    )
                    foundation.device = actual
                    self.settings["device"] = actual
                getattr(self.foundation, "close", lambda: None)()
                self.foundation = foundation
                self.index.foundation = foundation
                gc.collect()
                try:
                    import mlx.core as mx
                    if hasattr(mx, "clear_cache"):
                        mx.clear_cache()
                except ImportError:
                    pass
                await self.bus.publish(
                    "log", {"message": f"Device active: {actual} · {self.foundation.memory_mb():.0f} MB"}
                )
                await self.bus.publish("snapshot", self.state())
            except Exception as exc:  # noqa: BLE001
                await self.bus.publish("error", {"message": f"Device switch failed: {exc}"})
            finally:
                self._switching = False

    # ---------- lifecycle ----------

    async def start(self) -> None:
        self.bus.bind_loop(asyncio.get_running_loop())
        self._pipeline(1, "loading", "foundation model")
        try:
            await asyncio.to_thread(self.foundation.load)
            requested = self.settings["device"]
            device = set_compute_device(requested)
            if device != requested:
                self.settings["device"] = device
                self.foundation.device = device
                await self.bus.publish(
                    "log", {"message": f"GPU unavailable; falling back to CPU ({device})"}
                )
            await self.bus.publish(
                "log", {"message": f"Model loaded: {self.model_id} (4-bit, {device}, "
                                   f"{self.foundation.memory_mb():.0f} MB)"}
            )
        except Exception as exc:  # noqa: BLE001
            await self.bus.publish("error", {"message": f"Model load failed: {exc}"})
        self._pipeline(1, "done", "foundation model")

        self._pipeline(2, "loading", "semantic index")
        try:
            await asyncio.to_thread(self.index.load_or_build)
            await self._publish_index()
        except Exception as exc:  # noqa: BLE001
            await self.bus.publish("error", {"message": f"Index build failed: {exc}"})
        self._pipeline(2, "done", "semantic index")

        experts = await asyncio.to_thread(self.registry.load)
        self.active = experts[0] if experts else None
        self._pipeline(3, "done", "expert registry")
        await self.bus.publish("expert", {"list": self.registry.as_list(),
                                          "active": self.active.to_dict() if self.active else None})
        await self.bus.publish("metric", self.current_metrics())
        await self.bus.publish("snapshot", self.state())
        await self.bus.publish("log", {"message": "ACDF ready. The dashboard tracks every event."})

    def _pipeline(self, step: int, status: str, name: str, **extra) -> None:
        self.pipeline[str(step)] = {"status": status, "name": name, **extra}

    # ---------- state ----------

    def current_metrics(self) -> dict:
        lat = sorted(self.latencies)
        ttft = sorted(self.ttft)

        def pct(values: list[float], p: float) -> float:
            if not values:
                return 0.0
            return round(values[min(len(values) - 1, int(len(values) * p))], 1)

        return {
            **self.scores,
            "memory_mb": round(self.foundation.memory_mb(), 1),
            "ttft_ms": pct(ttft, 0.5),
            "token_ms_p50": pct(lat, 0.5),
            "token_ms_p95": pct(lat, 0.95),
            "samples": len(lat),
            "errors": self.improvement.count(),
            "uptime_s": int(time.time() - self.started_at),
        }

    def state(self) -> dict:
        return {
            "model": {"id": self.model_id, "loaded": self.foundation.ready,
                      "memory_mb": round(self.foundation.memory_mb(), 1)},
            "model_key": self.model_key,
            "models": [{"key": key, "label": spec["label"], "id": spec["id"]}
                       for key, spec in MODELS.items()],
            "settings": dict(self.settings),
            "devices": DEVICES,
            "device_active": active_compute_device(),
            "lora_scale": round(self.lora_scale, 4),
            "train_plan": self.train_plan(self.active.domain if self.active else None),
            "train_profiles": {key: spec["label"] for key, spec in TRAIN_PROFILES.items()},
            "train_profile_details": {
                key: {k: v for k, v in spec.items() if k != "label"}
                for key, spec in TRAIN_PROFILES.items()
            },
            "train_sources": TRAIN_SOURCE_LABELS,
            "eval_datasets": EVAL_DATASETS,
            "active": self.active.to_dict() if self.active else None,
            "mode": self.mode,
            "experts": self.registry.as_list(),
            "index": self.index.tree,
            "clusters": self.index.data.get("clusters", []),
            "index_meta": self.index.data.get("meta", {}),
            "index_rebuilding": self.index_rebuilding,
            "pipeline": self.pipeline,
            "metrics": self.current_metrics(),
            "improvement": self.improvement.summary(),
            "eval": {"running": self.eval_running, "dataset": self.settings["eval_dataset"],
                     "cancelled": self._eval_cancel},
            "history": self.bus.snapshot()[-120:],
        }

    # ---------- semantic index ----------

    async def _publish_index(self) -> None:
        await self.bus.publish(
            "knowledge_map",
            {"tree": self.index.tree, "clusters": self.index.data.get("clusters", []),
             "meta": self.index.data.get("meta", {})},
        )

    def index_node(self, node_id: str) -> dict | None:
        return self.index.node(node_id)

    def index_graph(self, max_leaves: int = 10) -> dict:
        return self.index.graph(max_leaves)

    async def rebuild_index(self, force: bool = True) -> dict:
        """Rebuild the live index from embeddings; coalesce concurrent requests."""
        if self._index_task and not self._index_task.done():
            self._index_dirty = True
            return {"started": False, "queued": True}
        task = asyncio.create_task(self._reindex_worker(force))
        self._index_task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return {"started": True, "queued": False}

    async def _reindex_worker(self, force: bool) -> None:
        self.index_rebuilding = True
        await self.bus.publish(
            "stage", {"step": 2, "name": "index_rebuild", "status": "running"}
        )
        try:
            async with self._lock:
                data = await asyncio.to_thread(self.index.load_or_build, force)
            await self._publish_index()
            await self.bus.publish(
                "log", {"message": f"Index rebuilt: {data['meta']['documents']} documents, "
                                   f"{data['meta']['clusters']} clusters "
                                   f"({data['meta']['fingerprint']})"}
            )
            await self.bus.publish("snapshot", self.state())
        except Exception as exc:  # noqa: BLE001
            await self.bus.publish("log", {"message": f"Index rebuild failed: {exc}"})
        finally:
            self.index_rebuilding = False
            self._index_task = None
            await self.bus.publish(
                "stage", {"step": 2, "name": "index_rebuild", "status": "done"}
            )
            if self._index_dirty:
                self._index_dirty = False
                await self.rebuild_index(force=True)

    # ---------- expert selection ----------

    async def _activate(self, domain: str) -> dict:
        expert = self.registry.select(domain)
        self.active = expert
        await self.bus.publish("expert", {"active": expert.to_dict(),
                                          "list": self.registry.as_list()})
        return {"expert": expert.to_dict(), "adapter": bool(expert.adapter)}

    async def select(self, domain: str) -> dict:
        async with self._lock:
            return await self._activate(domain)

    async def set_mode(self, mode: str) -> dict:
        if mode not in modes.MODES:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        return {"mode": mode}

    # ---------- chat ----------

    async def chat(self, domain: str, mode: str, message: str):
        if mode not in modes.MODES:
            mode = "Natural"
        self.mode = mode

        self._pipeline(1, "done", "select domain", domain=domain)
        yield await self.bus.publish("stage", {"step": 1, "name": "select_domain",
                                               "status": "done", "domain": domain})

        features = self.index.features_for(domain)
        self._pipeline(2, "done", "identify_features", features=features)
        yield await self.bus.publish("stage", {"step": 2, "name": "identify_features",
                                               "status": "done", "details": features})

        async with self._lock:
            activation = await self._activate(domain)
        self._pipeline(3, "done", "build expert", expert=activation["expert"])
        yield await self.bus.publish("stage", {"step": 3, "name": "build_expert",
                                               "status": "done", "details": activation})

        prompt = self.foundation.chat_prompt([
            {"role": "system", "content": modes.system_prompt(mode, domain, features)},
            {"role": "user", "content": message},
        ])
        text = ""
        started = time.perf_counter()
        first_token: float | None = None
        async with self._lock:
            async for kind, token in self.foundation.stream(
                prompt, self.settings["max_tokens"],
                temperature=self.settings["temperature"],
                adapter_path=activation["expert"].get("adapter"),
            ):
                if kind == "error":
                    yield await self.bus.publish("error", {"message": token})
                    continue
                if first_token is None:
                    first_token = time.perf_counter()
                    self.ttft.append(round((first_token - started) * 1000, 1))
                    self.ttft = self.ttft[-60:]
                text += token
                yield await self.bus.publish("token", {"text": token, "domain": domain, "mode": mode})
                now = time.perf_counter()
                self.latencies.append(round((now - (first_token or started)) * 1000 / max(1, len(text)), 2))

        rendered = modes.render(mode, text)
        await self.bus.publish("log", {"message": f"response {domain}/{mode}: {len(text)} characters"})
        yield await self.bus.publish("metric", self.current_metrics())
        yield await self.bus.publish("result", {"rendered": rendered, "text": text,
                                                "domain": domain, "mode": mode})

    async def answer_quiet(self, domain: str, question: str, max_tokens: int = 64,
                           temperature: float = 0.0) -> str:
        """Answer without token events, used by the evaluator."""
        if not self.foundation.ready:
            return ""
        features = self.index.features_for(domain)
        prompt = self.foundation.chat_prompt([
            {"role": "system", "content": modes.system_prompt("Natural", domain, features)},
            {"role": "user", "content": question},
        ])
        async with self._lock:
            expert = self.registry.select(domain)
            parts: list[str] = []
            async for kind, token in self.foundation.stream(
                prompt, max_tokens, temperature, adapter_path=expert.adapter
            ):
                if kind == "token":
                    parts.append(token)
        return "".join(parts).strip()

    # ---------- training / self-improvement ----------

    async def tune(self, expert_id: str) -> dict:
        expert = self.registry.get(expert_id)
        if expert is None:
            raise ValueError(f"Unknown expert: {expert_id}")
        task = asyncio.create_task(self._tune_worker(expert_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return {"started": True, "expert": expert_id}

    async def _tune_worker(self, expert_id: str) -> None:
        expert = self.registry.get(expert_id)
        if expert is None:
            return
        domain = expert.domain
        tune_started = time.monotonic()
        self._tuning = True
        self.registry.mark_training(expert_id)
        await self.bus.publish("expert", {"list": self.registry.as_list(),
                                          "message": f"Training {domain}…"})
        source = self.settings["train_dataset"]
        docs: list[dict] = []
        external: list[dict] = []
        for token in TRAIN_SOURCES.get(source, TRAIN_SOURCES[DEFAULT_TRAIN_SOURCE]):
            if token == "seed":
                docs = [
                    {"prompt": f"Domain: {domain}. {d['text'][:110]}", "completion": d["text"]}
                    for d in self.index.docs_for(domain)
                ][:6]
            elif token == "magicoder-all":
                external += external_examples(domain, MAGICODER_PATH, None)
            elif token == "magicoder-python-all":
                external += external_examples("Python", MAGICODER_PATH, None)
            else:
                external += external_examples(domain, token)
        samples = external + docs + self.improvement.examples(domain)
        if not samples:
            samples = [{"prompt": f"Domain: {domain}.", "completion": f"Expert in {domain}."}]

        plan = self.train_plan(domain)
        if self.settings["epochs"] > 0:
            self.settings["iters"] = plan["iters"]
        total_steps = max(1, int(plan["iters"]))
        grad_accum = max(1, int(self.settings["grad_accumulation_steps"]))
        micro_iters = total_steps * grad_accum
        report_every = max(1, int(self.settings["eval_every"]) * grad_accum)
        await self.bus.publish(
            "stage", {"step": 3, "name": "tune", "status": "planning",
                      "elapsed_s": round(time.monotonic() - tune_started, 1),
                      "details": {"examples": len(samples), "steps_per_epoch": plan["steps_per_epoch"],
                                  "iters": total_steps, "epochs": plan["epochs"]}}
        )
        await self.bus.publish(
            "log", {"message": f"Plan {source}: {len(samples)} examples · effective batch "
                               f"{plan['effective_batch']} · {plan['steps_per_epoch']} steps/epoch · "
                               f"{total_steps} steps · {plan['epochs']} epochs"}
        )

        adapter_path = ADAPTERS_DIR / f"{self.registry._slug(domain)}_{int(time.time())}.safetensors"

        def train_sync() -> None:
            set_compute_device(self.settings["device"])
            import mlx.core as mx
            import mlx.optimizers as optim
            from mlx_lm import load
            from mlx_lm.tuner.datasets import CacheDataset, create_dataset
            from mlx_lm.tuner.trainer import TrainingArgs, train
            from mlx_lm.tuner.utils import linear_to_lora_layers

            model, tokenizer = load(str(self.model_path), lazy=False)
            model.freeze()
            linear_to_lora_layers(model, LORA["num_layers"],
                                  {"rank": self.settings["lora_rank"],
                                   "scale": self.lora_scale,
                                   "dropout": self.settings["lora_dropout"]})
            cfg = SimpleNamespace(mask_prompt=False, prompt_feature="prompt",
                                  text_feature="text", completion_feature="completion",
                                  chat_feature="messages")
            # Tokenize the 38K examples in a thread, not in the FastAPI event loop.
            dataset = create_dataset(samples, tokenizer, cfg)
            micro_batch = int(self.settings["batch_size"])
            valid_samples = (samples * micro_batch)[:micro_batch]
            valid = create_dataset(valid_samples, tokenizer, cfg)

            lr_schedule = make_lr_schedule(
                float(self.settings["learning_rate"]), total_steps,
                float(self.settings["warmup_ratio"]),
            )

            args = TrainingArgs(
                batch_size=micro_batch, iters=micro_iters,
                val_batches=TRAIN["val_batches"],
                steps_per_report=report_every, steps_per_eval=report_every,
                steps_per_save=micro_iters,
                adapter_file=str(adapter_path),
                max_seq_length=self.settings["max_seq_length"], grad_checkpoint=True,
                grad_accumulation_steps=grad_accum,
            )
            opt = optim.Adam(learning_rate=lr_schedule)
            train(
                model=model, optimizer=opt,
                train_dataset=CacheDataset(dataset), val_dataset=CacheDataset(valid),
                args=args, training_callback=_TrainingCallback(
                    self.bus, grad_accum, total_steps, started_at=tune_started
                ),
            )
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()

        try:
            if self.model_key == "fake":
                adapter_path.write_bytes(b"ACDF-FAKE-ADAPTER")
            else:
                await asyncio.to_thread(train_sync)
            updated = self.registry.mark_trained(expert_id, adapter_path)
            if updated and self.active and self.active.domain == domain:
                self.active = updated
            self.improvement.clear(domain)
            await self.rebuild_index(force=True)
            tuning_elapsed = time.monotonic() - tune_started
            await self.bus.publish(
                "stage", {"step": 3, "name": "tune", "status": "done",
                          "elapsed_s": round(tuning_elapsed, 1), "eta_s": 0,
                          "details": {"domain": domain, "iteration": total_steps,
                                      "total": total_steps}}
            )
            await self.bus.publish("expert", {"list": self.registry.as_list(),
                                              "active": self.active.to_dict() if self.active else None,
                                              "message": f"{domain} trained → v{updated.version if updated else '?'}"})
            await self.bus.publish("log", {"message": f"Adapter saved: {adapter_path.name} "
                                                     f"({adapter_path.stat().st_size // 1024} KB) · "
                                                      f"training {human_duration(tuning_elapsed)}"})
        except Exception as exc:  # noqa: BLE001
            self.registry.mark_failed(expert_id)
            await self.bus.publish(
                "stage", {"step": 3, "name": "tune", "status": "error",
                          "details": {"domain": domain, "total": total_steps}}
            )
            await self.bus.publish("error", {"message": f"Training {domain}: {exc}"})
        finally:
            self._tuning = False

    async def correct(self, domain: str, prompt: str, correction: str) -> dict:
        count = self.improvement.add(domain, prompt, correction)
        await self.bus.publish(
            "log", {"message": f"Correction saved for self-improvement: {domain} ({count} total)"}
        )
        await self.bus.publish("metric", self.current_metrics())
        await self.rebuild_index(force=True)
        return {"collected": count, "reindexing": True}

    async def compose(self, ids: list[str], weights: list[float] | None = None,
                      name: str | None = None) -> dict:
        weights = weights or [1.0 / len(ids)] * len(ids)
        expert = self.registry.compose(ids, weights, name)
        self.active = expert
        await self.bus.publish("expert", {"list": self.registry.as_list(),
                                          "active": expert.to_dict(),
                                          "message": f"Composed: {expert.domain}"})
        return {"expert": expert.to_dict()}

    async def evaluate(self, dataset: str | None = None, background: bool = False) -> dict:
        dataset = dataset or self.settings["eval_dataset"]
        if dataset not in EVAL_DATASETS:
            raise ValueError(f"Unknown evaluation dataset: {dataset}")
        if self.eval_running:
            raise ValueError("A benchmark is already running. Use Stop benchmark.")
        self.settings["eval_dataset"] = dataset
        self._eval_cancel = False
        if background:
            task = asyncio.create_task(self._evaluate_worker(dataset))
            self._eval_task = task
            task.add_done_callback(lambda _: None)  # errors are published by the worker
            return {"started": True, "dataset": dataset}
        return await self._evaluate_worker(dataset)

    async def stop_evaluate(self) -> dict:
        if not self.eval_running:
            return {"stopped": False}
        self._eval_cancel = True
        await self.bus.publish(
            "log", {"message": "Benchmark stop requested; finishing the current example…"}
        )
        return {"stopped": True}

    async def _evaluate_worker(self, dataset: str) -> dict:
        await self.bus.publish(
            "stage", {"step": 4, "name": "evaluate", "status": "running",
                      "details": {"dataset": dataset}}
        )
        try:
            result = await self.evaluator.run(dataset)
            if "error" in result:
                return result
            self.scores.update({k: v for k, v in result.items() if k != "details"})
            await self.bus.publish("metric", self.current_metrics())
            status = "stopped" if result.get("cancelled") else "done"
            await self.bus.publish(
                "log",
                {"message": f"benchmark {dataset}: {result['cases']}/{result['total']} · "
                            f"accuracy={(result['accuracy'] * 100):.1f}% · "
                            f"quality={(result['quality_score'] * 100):.1f}% "
                            f"({result['quality_scope']}) · "
                            f"OOD={(result['ood_refusal'] * 100):.0f}% · "
                            f"time={human_duration(result['elapsed_s'])}"
                            + (f" · report={result['report_file']}"
                               if result.get("report_file") else "")},
            )
            await self.bus.publish(
                "stage", {"step": 4, "name": "evaluate", "status": status,
                          "elapsed_s": result["elapsed_s"],
                          "eta_s": 0 if status == "done" else None,
                          "details": {"dataset": dataset, "done": result["cases"],
                                      "total": result["total"],
                                      "accuracy": result["accuracy"],
                                      "quality_score": result["quality_score"],
                                      "quality_scope": result["quality_scope"],
                                      "report_file": result.get("report_file")}}
            )
            return result
        except Exception as exc:  # noqa: BLE001
            await self.bus.publish("error", {"message": f"Benchmark: {exc}"})
            await self.bus.publish(
                "stage", {"step": 4, "name": "evaluate", "status": "error",
                          "details": {"dataset": dataset}}
            )
            return {"dataset": dataset, "error": str(exc)}
        finally:
            self._eval_task = None
            await self.bus.publish("snapshot", self.state())
