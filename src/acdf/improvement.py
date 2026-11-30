"""Self-improvement: session corrections feed a LoRA update, never the base."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

from .config import ERRORS_PATH, LANG_TO_DOMAIN, TRAIN_PATH


class ImprovementBuffer:
    def __init__(self, path: Path = ERRORS_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [
            json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def add(self, domain: str, prompt: str, correction: str) -> int:
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "domain": domain,
            "prompt": prompt,
            "completion": correction,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return self.count(domain)

    def count(self, domain: str | None = None) -> int:
        items = self._read()
        if domain is None:
            return len(items)
        return sum(i["domain"].lower() == domain.lower() for i in items)

    def examples(self, domain: str) -> list[dict]:
        return [
            {"prompt": i["prompt"], "completion": i["completion"]}
            for i in self._read()
            if i["domain"].lower() == domain.lower()
        ][-12:]

    def clear(self, domain: str) -> None:
        kept = [i for i in self._read() if i["domain"].lower() != domain.lower()]
        self.path.write_text(
            "\n".join(json.dumps(i, ensure_ascii=False) for i in kept) + ("\n" if kept else ""),
            encoding="utf-8",
        )

    def summary(self) -> dict:
        counts: dict[str, int] = defaultdict(int)
        for item in self._read():
            counts[item["domain"]] += 1
        return dict(counts)


def external_examples(domain: str, path: Path = TRAIN_PATH,
                      limit: int | None = 32) -> list[dict]:
    """Optional domain-filtered training examples.

    Accepts two JSONL formats:
      * ``{"domain", "prompt", "completion"}``
      * ``{"lang", "instruction", "response"}`` (locally downloaded Magicoder)

    ``limit=None`` returns every matching example (e.g. 38K for Python).
    Missing files and invalid lines are ignored — ``Tune`` still works
    without external data.
    """
    path = Path(path)
    if not path.exists():
        return []
    result: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            row_domain = row.get("domain") or LANG_TO_DOMAIN.get(
                str(row.get("lang", "")).lower()
            )
            if str(row_domain or "").lower() != domain.lower():
                continue
            prompt = row.get("prompt") or row.get("instruction")
            completion = row.get("completion") or row.get("response")
            if not (isinstance(prompt, str) and isinstance(completion, str)):
                continue
            if not prompt.strip() or not completion.strip():
                continue
            result.append({"prompt": prompt, "completion": completion})
            if limit is not None and len(result) >= limit:
                break
    return result
