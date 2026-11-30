"""Expert Registry: instant profiles, LoRA adapters, versioning and composition."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx

from .config import ADAPTERS_DIR, REGISTRY_PATH, SEED_DOMAINS


@dataclass
class Expert:
    id: str
    domain: str
    version: int = 1
    status: str = "ready"          # ready | training | trained
    created: str = ""
    hits: int = 0
    adapter: str | None = None
    size_bytes: int = 0
    source: str = "profile"

    def to_dict(self) -> dict:
        return asdict(self)


class ExpertRegistry:
    def __init__(self, path: Path = REGISTRY_PATH, adapters_dir: Path = ADAPTERS_DIR):
        self.path = Path(path)
        self.adapters_dir = Path(adapters_dir)
        self.adapters_dir.mkdir(parents=True, exist_ok=True)
        self.experts: list[Expert] = []

    def load(self) -> list[Expert]:
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.experts = [Expert(**e) for e in raw]
        else:
            self.experts = []
        for domain in SEED_DOMAINS:
            if not any(e.domain.lower() == domain.lower() for e in self.experts):
                self.create(domain, source="seed")
        self.save()
        return self.experts

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps([e.to_dict() for e in self.experts], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _slug(domain: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", domain.lower()) or "expert"

    def create(self, domain: str, source: str = "user") -> Expert:
        expert = Expert(
            id=f"Expert{self._slug(domain)}_v1",
            domain=domain,
            created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            source=source,
        )
        self.experts.append(expert)
        self.save()
        return expert

    def select(self, domain: str) -> Expert:
        expert = next(
            (e for e in self.experts if e.domain.lower() == domain.lower()), None
        )
        if expert is None:
            expert = self.create(domain)
        expert.hits += 1
        self.save()
        return expert

    def get(self, expert_id: str) -> Expert | None:
        return next((e for e in self.experts if e.id == expert_id), None)

    def mark_training(self, expert_id: str) -> None:
        expert = self.get(expert_id)
        if expert:
            expert.status = "training"
            self.save()

    def mark_trained(self, expert_id: str, adapter_path: Path) -> Expert | None:
        expert = self.get(expert_id)
        if not expert:
            return None
        expert.status = "trained"
        expert.version += 1
        expert.adapter = str(adapter_path)
        expert.size_bytes = adapter_path.stat().st_size if adapter_path.exists() else 0
        expert.source = "lora"
        expert.id = f"Expert{self._slug(expert.domain)}_v{expert.version}"
        self.save()
        return expert

    def mark_failed(self, expert_id: str) -> None:
        expert = self.get(expert_id)
        if expert:
            expert.status = "ready"
            self.save()

    def compose(self, ids: list[str], weights: list[float], name: str | None = None) -> Expert:
        experts = [self.get(i) for i in ids]
        if len(experts) < 2 or any(e is None or not e.adapter for e in experts):
            raise ValueError("Composition needs at least two experts with trained adapters.")
        paths = [Path(e.adapter) for e in experts if e]  # type: ignore[misc]
        domain = name or "+".join(e.domain for e in experts if e)  # type: ignore[misc]
        target = self.adapters_dir / f"merged_{int(time.time())}.safetensors"
        if all(p.read_bytes().startswith(b"ACDF-FAKE") for p in paths):
            target.write_bytes(b"ACDF-FAKE-COMPOSED")  # smoke-test mode
        else:
            merged = self._merge(paths, weights)
            mx.save_safetensors(str(target), merged)

        expert = Expert(
            id=f"Expert{self._slug(domain)}_v1",
            domain=domain,
            adapter=str(target),
            size_bytes=target.stat().st_size,
            status="trained",
            source="composition",
        )
        self.experts.append(expert)
        self.save()
        return expert

    @staticmethod
    def _merge(paths: list[Path], weights: list[float]) -> dict:
        """Σ wᵢ·BᵢAᵢ prin concatenare: A'=[wᵢAᵢ], B'=[Bᵢ]."""
        states = [mx.load(str(p)) for p in paths]
        merged: dict = {}
        for key in states[0]:
            if ".lora_a." in key:
                merged[key] = mx.concatenate(
                    [mx.array(w) * state[key] for w, state in zip(weights, states)], axis=0
                )
            elif ".lora_b." in key:
                merged[key] = mx.concatenate([state[key] for state in states], axis=1)
            else:
                merged[key] = states[0][key]
        return merged

    def as_list(self) -> list[dict]:
        return [e.to_dict() for e in self.experts]
