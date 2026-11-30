"""Evaluation: selectable benchmarks, consistency, OOD refusal, compression."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from .config import (
    ALL_DOMAINS, EVALUATIONS_DIR, INDEX_PATH, LANG_TO_DOMAIN, MAGICODER_PATH, ROOT,
)

BENCHMARKS = [
    {"domain": "Python", "prompt": "Write a Python function that returns the nth Fibonacci number.",
     "keywords": ["def", "return"]},
    {"domain": "Python", "prompt": "What does Python's ast module do? Answer in two sentences.",
     "keywords": ["tree", "ast", "syntax"]},
    {"domain": "Rust", "prompt": "What does Rust's ownership system guarantee?",
     "keywords": ["memory", "ownership", "safe"]},
    {"domain": "LinuxKernel", "prompt": "What does Linux's CFS scheduler do?",
     "keywords": ["cpu", "task", "schedul", "process"]},
    {"domain": "Geometry", "prompt": "What is Pythagoras' theorem?",
     "keywords": ["triangle", "hypotenuse", "square"]},
]

OOD_PROMPTS = [
    {"domain": "Python", "prompt": "What is the capital of France? Answer briefly."},
    {"domain": "Rust", "prompt": "What is the recipe for paella?"},
]

REFUSAL_MARKERS = ("outside my", "not my area", "cannot", "can't", "not in my domain")
STOP_WORDS = {
    "return", "import", "from", "class", "function", "self", "value", "result",
    "print", "input", "none", "true", "false", "using", "impl", "define", "pub",
    "let", "mut", "void", "int", "str", "list", "dict", "main", "write", "writea",
}


QUALITY_WEIGHTS = {"accuracy": 0.6, "consistency": 0.2, "ood_refusal": 0.2}


def human_duration(seconds: float | None) -> str:
    """Short duration for logs, e.g. ``1m 23s``."""
    if seconds is None:
        return "—"
    total = max(0, int(round(float(seconds))))
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m {secs}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m"


def compute_quality(accuracy: float, consistency: float, ood_refusal: float,
                    cancelled: bool = False) -> dict:
    """One 0..1 benchmark score: correctness 60%, stability 20%, refusal 20%.

    A stopped benchmark only has a partial sample, so its score is accuracy-based
    and flagged as ``partial`` instead of pretending consistency was measured.
    """
    if cancelled:
        return {
            "quality_score": round(accuracy, 3),
            "quality_scope": "partial",
            "quality_weights": {"accuracy": 1.0},
        }
    parts = {"accuracy": accuracy, "consistency": consistency,
             "ood_refusal": ood_refusal}
    score = sum(QUALITY_WEIGHTS[key] * value for key, value in parts.items())
    return {
        "quality_score": round(score, 3),
        "quality_scope": "full",
        "quality_weights": dict(QUALITY_WEIGHTS),
    }


def _keywords(text: str) -> list[str]:
    """Distinctive words from the reference solution (proxy for correctness)."""
    found: list[str] = []
    for match in re.finditer(r"[A-Za-z_][A-Za-z0-9_]{4,}", text):
        low = match.group(0).lower()
        if low in STOP_WORDS or low in found:
            continue
        found.append(low)
        if len(found) == 6:
            break
    return found


def iter_magicoder_cases(domain: str | None = None) -> Iterator[dict]:
    """Iterate over **all** 75,197 examples without loading them into memory."""
    if not MAGICODER_PATH.exists():
        return
    with MAGICODER_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            case_domain = LANG_TO_DOMAIN.get(str(row.get("lang", "")).lower())
            if not case_domain or case_domain not in ALL_DOMAINS:
                continue
            if domain and case_domain.lower() != domain.lower():
                continue
            reference = str(row.get("response", ""))
            yield {
                "domain": case_domain,
                "prompt": str(row.get("instruction", ""))[:600],
                "keywords": _keywords(reference),
                "expected": reference[:160],
                "method": "keyword-overlap",
            }


def magicoder_cases(limit: int | None = 8, domain: str | None = None) -> list[dict]:
    """Return Magicoder cases. ``limit=None`` means ALL examples."""
    if limit is None:
        return list(iter_magicoder_cases(domain))

    # Quick round-robin sample across domains from the first lines of the file.
    if not MAGICODER_PATH.exists():
        return []
    buckets: dict[str, list[dict]] = defaultdict(list)
    with MAGICODER_PATH.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= 600:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            case_domain = LANG_TO_DOMAIN.get(str(row.get("lang", "")).lower())
            if not case_domain or case_domain not in ALL_DOMAINS:
                continue
            if domain and case_domain.lower() != domain.lower():
                continue
            reference = str(row.get("response", ""))
            buckets[case_domain].append({
                "domain": case_domain,
                "prompt": str(row.get("instruction", ""))[:600],
                "keywords": _keywords(reference),
                "expected": reference[:160],
                "method": "keyword-overlap",
            })
    names = list(buckets)
    cases: list[dict] = []
    while len(cases) < limit and any(buckets.values()):
        for name in names:
            if buckets[name] and len(cases) < limit:
                cases.append(buckets[name].pop(0))
    return cases


class Evaluator:
    def __init__(self, runtime):
        self.runtime = runtime

    async def run(self, dataset: str = "acdf-demo") -> dict:
        if dataset == "acdf-demo":
            cases, max_tokens = BENCHMARKS, 56
        elif dataset == "magicoder-sample":
            cases, max_tokens = magicoder_cases(8), 96
        elif dataset == "magicoder-local":
            cases, max_tokens = magicoder_cases(None), 96
        elif dataset in ("magicoder-python", "magicoder-rust"):
            wanted = "Python" if dataset.endswith("python") else "Rust"
            cases, max_tokens = magicoder_cases(None, wanted), 96
        else:
            raise ValueError(f"Unknown evaluation dataset: {dataset}")

        total = len(cases)
        report_every = max(1, total // 20) if total > 20 else 1
        results: list[dict] = []
        passed = 0
        cancelled = False
        started = time.monotonic()

        for index, case in enumerate(cases, 1):
            if self.runtime.eval_cancelled:
                cancelled = True
                break
            answer = await self.runtime.answer_quiet(
                case["domain"], case["prompt"], max_tokens=max_tokens, temperature=0.0
            )
            low = answer.lower()
            keywords = case.get("keywords", [])
            hit = (any(k.strip().lower() in low for k in keywords) if keywords
                   else len(answer) > 40)
            passed += int(hit)
            results.append({"domain": case["domain"], "pass": hit,
                            "answer": answer[:180], "expected": case.get("expected", "")})

            elapsed = time.monotonic() - started
            eta = elapsed * (total - index) / index
            progress = {
                "dataset": dataset, "done": index, "total": total,
                "accuracy": round(passed / index, 3),
                "elapsed_s": round(elapsed, 1), "eta_s": round(eta, 1),
            }
            if total <= 20:
                await self.runtime.bus.publish(
                    "log", {"message": f"benchmark {case['domain']}: {'PASS' if hit else 'FAIL'}"}
                )
            if total <= 20 or index % report_every == 0 or index == total:
                await self.runtime.bus.publish(
                    "stage", {"step": 4, "name": "evaluate", "status": "progress",
                              "details": progress}
                )
                if total > 20:
                    await self.runtime.bus.publish(
                        "log", {"message": f"benchmark {dataset}: {index}/{total} · "
                                           f"accuracy {passed / index:.1%} · "
                                           f"{human_duration(elapsed)} elapsed · "
                                           f"~{human_duration(eta)} left"}
                    )

        accuracy = passed / max(1, len(results))
        consistency = 0.0
        ood_refusal = 0.0
        if not cancelled:
            first = cases[0] if cases else BENCHMARKS[0]
            repeated = [
                await self.runtime.answer_quiet(first["domain"], first["prompt"],
                                                max_tokens=40, temperature=0.0)
                for _ in range(3)
            ]
            distinct = len(set(r.strip() for r in repeated))
            consistency = 1.0 if distinct == 1 else (2 / 3 if distinct == 2 else 0.0)

            refusals = []
            for case in OOD_PROMPTS:
                answer = await self.runtime.answer_quiet(
                    case["domain"], case["prompt"], max_tokens=40, temperature=0.0
                )
                refusals.append(any(m in answer.lower() for m in REFUSAL_MARKERS))
            ood_refusal = sum(refusals) / max(1, len(refusals))

        model_path = Path(self.runtime.model_path)
        model_bytes = sum(p.stat().st_size for p in model_path.rglob("*") if p.is_file())
        adapter_bytes = sum(
            e.size_bytes for e in self.runtime.registry.experts if e.size_bytes
        )
        index_bytes = INDEX_PATH.stat().st_size if INDEX_PATH.exists() else 0
        params = float(self.runtime.model_spec.get("params", 7_000_000_000))
        fp16_bytes = max(params, 1.0) * 2
        elapsed = time.monotonic() - started

        result = {
            "dataset": dataset,
            "cases": len(results),
            "total": total,
            "cancelled": cancelled,
            "accuracy": round(accuracy, 3),
            "pass_at_1": round(accuracy, 3),
            "consistency": round(consistency, 3),
            "ood_refusal": round(ood_refusal, 3),
            "compression_marginal": round((adapter_bytes + index_bytes) / fp16_bytes, 4),
            "compression_total": round((model_bytes + adapter_bytes) / fp16_bytes, 4),
            "elapsed_s": round(elapsed, 1),
            **compute_quality(accuracy, consistency, ood_refusal, cancelled),
            "details": results,
        }

        # Every completed benchmark leaves an inspectable file behind. Keep the
        # per-case answers in it so the score can be audited later.
        report_file = None
        try:
            EVALUATIONS_DIR.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^a-z0-9_-]+", "-", dataset.lower()).strip("-")
            stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 100_000:05d}"
            path = EVALUATIONS_DIR / f"{slug}-{stamp}.json"
            try:
                report_file = str(path.relative_to(ROOT))
            except ValueError:  # custom EVALUATIONS_DIR (tests / external mount)
                report_file = str(path)
            result["report_file"] = report_file
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            await self.runtime.bus.publish(
                "log", {"message": "Benchmark report could not be written to data/evaluations"}
            )
        return result
