"""Fast tests that do not load the multi-gigabyte model."""

import asyncio
import json
import tempfile
import time
from pathlib import Path

from acdf.events import EventBus
from acdf.experts import ExpertRegistry
from acdf.modes import render, system_prompt
from acdf.improvement import ImprovementBuffer, external_examples


def test_event_bus():
    bus = EventBus(maxlen=3)

    async def run():
        q = bus.subscribe()
        await bus.publish("log", {"message": "a"})
        await bus.publish("log", {"message": "b"})
        first = await q.get()
        assert first["payload"]["message"] == "a"
        assert len(bus.snapshot()) == 2
        bus.unsubscribe(q)

    asyncio.run(run())


def test_registry_seed_and_select():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reg = ExpertRegistry(root / "registry.json", root / "adapters")
        reg.load()
        assert {e.domain for e in reg.experts} == {"Python", "LinuxKernel", "Rust"}
        expert = reg.select("Python")
        assert expert.hits == 1
        assert reg.get(expert.id) is not None


def test_modes():
    assert render("Code", "```python\nx = 1\n```")["kind"] == "code"
    assert render("AST", "Function\n  Body")["kind"] == "tree"
    graph = render("Graph", '{"nodes": [], "edges": []}')
    assert graph["kind"] == "graph" and graph["parsed"] is not None
    assert "Python" in system_prompt("Code", "Python", {"top_terms": ["ast"]})


def test_improvement_buffer():
    with tempfile.TemporaryDirectory() as tmp:
        buf = ImprovementBuffer(Path(tmp) / "errors.jsonl")
        assert buf.add("Python", "q", "a") == 1
        assert buf.examples("Python") == [{"prompt": "q", "completion": "a"}]
        buf.clear("Python")
        assert buf.count() == 0


def test_external_examples():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "train.jsonl"
        path.write_text(
            json.dumps({"domain": "Python", "prompt": "p1", "completion": "c1"}) + "\n"
            + json.dumps({"domain": "Rust", "prompt": "p2", "completion": "c2"}) + "\n"
            + "invalid line\n",
            encoding="utf-8",
        )
        assert external_examples("Python", path) == [{"prompt": "p1", "completion": "c1"}]
        assert external_examples("Python", path, None) == [{"prompt": "p1", "completion": "c1"}]
        assert external_examples("Rust", path) == [{"prompt": "p2", "completion": "c2"}]
        assert external_examples("Python", Path(tmp) / "missing.jsonl") == []


def test_dynamic_index_and_drill_down():
    from acdf.foundation import FakeFoundation
    from acdf.index import SemanticIndex

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        corpus = root / "seed.json"
        corrections = root / "errors.jsonl"
        docs = [
            {"id": f"d{i}", "domain": "Python" if i < 3 else "Rust",
             "text": f"topic python function {i}" if i < 3 else f"topic rust ownership {i}"}
            for i in range(6)
        ]
        corpus.write_text(json.dumps(docs), encoding="utf-8")
        idx = SemanticIndex(
            FakeFoundation(), corpus_path=corpus,
            index_path=root / "index.json", embeddings_path=root / "embeddings.npy",
            corrections_path=corrections,
        )
        first = idx.load_or_build()
        assert first["meta"]["documents"] == 6
        assert first["meta"]["clusters"] >= 2
        root_node = idx.node("root")
        cluster_id = root_node["children"][0]["id"]
        cluster = idx.node(cluster_id)
        assert cluster["type"] == "cluster" and cluster["children"]
        leaf_id = cluster["children"][0]["id"]
        leaf = idx.node(leaf_id)
        assert leaf["type"] == "document" and len(leaf["breadcrumb"]) == 3
        assert leaf["documents"][0]["id"] == leaf_id
        graph = idx.graph()
        assert {"root", cluster_id, leaf_id} <= {n["id"] for n in graph["nodes"]}
        assert graph["links"]

        old_fingerprint = first["meta"]["fingerprint"]
        corrections.write_text(
            json.dumps({"domain": "Python", "prompt": "p", "completion": "c"}) + "\n",
            encoding="utf-8",
        )
        updated = idx.load_or_build()
        assert updated["meta"]["fingerprint"] != old_fingerprint
        assert updated["meta"]["documents"] == 7
        assert updated["meta"]["sources"].get("correction") == 1


def test_settings_validation():
    from acdf.runtime import Runtime

    rt = Runtime()

    async def run():
        result = await rt.update_settings({"iters": 12, "temperature": 0.1})
        assert result["applied"]["iters"] == 12
        assert rt.settings["temperature"] == 0.1
        try:
            await rt.update_settings({"iters": 99_999})
        except ValueError:
            pass
        else:
            raise AssertionError("out-of-range iters should be rejected")

    asyncio.run(run())


def test_shared_mlx_stream_is_cached():
    from acdf.foundation import set_compute_device, shared_stream

    actual = set_compute_device("cpu")
    assert actual == "cpu"
    assert shared_stream("cpu") is shared_stream("cpu")
    assert set_compute_device("cpu") == actual


def test_device_setting_and_state():
    from acdf.runtime import Runtime

    rt = Runtime()

    async def no_switch():
        rt._switching = False

    rt._switch_device = no_switch  # do not reload the model in tests

    async def run():
        result = await rt.update_settings({"device": "cpu"})
        assert result["applied"]["device"] == "cpu"
        assert result["reloading"] == "device"
        snap = rt.state()
        assert "cpu" in snap["devices"]
        assert snap["device_active"] in snap["devices"]
        try:
            await rt.update_settings({"device": "cuda"})
        except ValueError:
            pass
        else:
            raise AssertionError("unknown device should be rejected")
        rt._tuning = True
        try:
            await rt.update_settings({"device": "gpu"})
        except ValueError:
            pass
        else:
            raise AssertionError("device change during tuning should be rejected")
        finally:
            rt._tuning = False

    asyncio.run(run())


def test_tune_progress_event_shape():
    from acdf.runtime import _TrainingCallback

    bus = EventBus()
    callback = _TrainingCallback(bus, grad_accum=4, total_steps=10,
                                 started_at=time.monotonic() - 10)

    async def run():
        bus.bind_loop(asyncio.get_running_loop())
        queue = bus.subscribe()
        callback.on_train_loss_report({"iteration": 4, "train_loss": 0.25,
                                       "learning_rate": 1e-4})
        await asyncio.sleep(0)
        event = await queue.get()
        payload = event["payload"]
        assert event["type"] == "stage"
        assert payload["step"] == 3 and payload["name"] == "tune"
        assert payload["status"] == "progress"
        assert payload["iteration"] == 1
        assert payload["total"] == 10
        assert payload["micro_iteration"] == 4
        assert payload["elapsed_s"] >= 10
        assert payload["eta_s"] >= 90  # 1 of 10 steps done after ~10 s
        bus.unsubscribe(queue)

    asyncio.run(run())


def test_quality_score():
    from acdf.evaluation import compute_quality, human_duration

    full = compute_quality(0.8, 1.0, 0.5)
    assert full["quality_score"] == round(0.6 * 0.8 + 0.2 + 0.1, 3)
    assert full["quality_scope"] == "full"
    partial = compute_quality(0.8, 0.0, 0.0, cancelled=True)
    assert partial["quality_score"] == 0.8
    assert partial["quality_scope"] == "partial"
    assert human_duration(83) == "1m 23s"
    assert human_duration(None) == "—"


def test_benchmark_report_timing_and_quality(tmp_path, monkeypatch):
    import acdf.evaluation as evaluation
    from acdf.evaluation import Evaluator

    class Bus:
        def __init__(self):
            self.events = []

        async def publish(self, kind, payload):
            self.events.append((kind, payload))

    class Registry:
        experts = []

    class FakeRuntime:
        eval_cancelled = False
        bus = Bus()
        registry = Registry()
        model_path = tmp_path
        model_spec = {"params": 1}

        async def answer_quiet(self, domain, prompt, max_tokens=56, temperature=0.0):
            return ("def return ast tree syntax memory ownership safe "
                    "cpu task triangle hypotenuse")

    monkeypatch.setattr(evaluation, "EVALUATIONS_DIR", tmp_path / "evaluations")
    result = asyncio.run(Evaluator(FakeRuntime()).run("acdf-demo"))
    stages = [p for kind, p in FakeRuntime.bus.events
              if kind == "stage" and p.get("status") == "progress"]
    assert stages and all("elapsed_s" in s["details"] and "eta_s" in s["details"]
                          for s in stages)
    assert result["quality_score"] == 0.8  # accuracy 1, consistency 1, OOD 0
    assert result["elapsed_s"] >= 0
    report = tmp_path / "evaluations" / Path(result["report_file"]).name
    assert report.exists()
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["quality_score"] == result["quality_score"]
    assert len(saved["details"]) == result["cases"]


def test_warmup_schedule_under_mx_compile():
    from functools import partial

    import mlx.core as mx
    import mlx.optimizers as optim
    from acdf.runtime import make_lr_schedule

    for warmup_ratio, expected in ((0.0, 2e-4), (0.03, 2e-4 / 143.52)):
        opt = optim.Adam(learning_rate=make_lr_schedule(2e-4, 4784, warmup_ratio))
        params = {"w": mx.array([1.0, 2.0])}
        grads = {"w": mx.array([0.1, -0.1])}
        state = [params, opt.state, grads]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(params, optimizer_state, grads):
            opt.state = optimizer_state
            opt.update(grads, params)
            return params, opt.state, grads

        params, optimizer_state, _ = step(params, opt.state, grads)
        mx.eval(params, optimizer_state)
        assert optimizer_state["learning_rate"].item() > 0
        assert abs(optimizer_state["learning_rate"].item() - expected) < expected * 0.02


def test_python_38k_profile():
    from acdf.runtime import Runtime

    rt = Runtime()

    async def no_switch():
        rt._switching = False

    rt._switch_model = no_switch  # do not load the 7B model in tests

    async def run():
        result = await rt.update_settings({"profile": "python-38k"})
        s = rt.settings
        assert result["applied"]["profile"] == "python-38k"
        assert s["learning_rate"] == 2e-4
        assert s["lora_rank"] == 64
        assert s["lora_alpha"] == 128
        assert s["lora_dropout"] == 0.05
        assert s["warmup_ratio"] == 0.03
        assert rt.lora_scale == 2.0
        plan = result["applied"]["plan"]
        assert plan["examples"] == 38_284
        assert plan["effective_batch"] == 16
        assert plan["steps_per_epoch"] == 2_392
        assert plan["iters"] == 4_784
        assert plan["micro_iters"] == 19_136

    asyncio.run(run())


def test_gui_options_exposed():
    from acdf.config import EVAL_DATASETS, MODELS
    from acdf.server import app

    assert {"qwen2.5-7b-4bit", "qwen2.5-0.5b-4bit"} <= set(MODELS)
    assert "magicoder-python" in EVAL_DATASETS
    paths = {getattr(route, "path", "") for route in app.routes}
    assert {"/api/settings", "/api/index", "/api/index/node/{node_id}",
            "/api/index/rebuild", "/api/evaluate/stop"} <= paths


def test_index_state_exposed():
    from acdf.runtime import Runtime

    snap = Runtime().state()
    assert "index_meta" in snap
    assert "index_rebuilding" in snap
    assert isinstance(snap["index"], dict)
    assert snap["train_profile_details"]["python-38k"]["epochs"] == 2


def test_magicoder_local():
    from acdf.config import MAGICODER_PATH

    if not MAGICODER_PATH.exists():
        return  # optional dataset not downloaded yet
    from acdf.evaluation import magicoder_cases

    cases = magicoder_cases(8)
    assert len(cases) == 8
    assert {c["domain"] for c in cases}
    assert external_examples("Rust", MAGICODER_PATH, 3)


def test_magicoder_all():
    from acdf.config import MAGICODER_PATH

    if not MAGICODER_PATH.exists():
        return
    from acdf.evaluation import magicoder_cases

    cases = magicoder_cases(None)
    assert len(cases) == 75_197
    assert len(magicoder_cases(None, "Rust")) == 4_695


def test_corpus_valid():
    from acdf.config import CORPUS_PATH

    docs = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    assert len(docs) >= 24
    assert all({"id", "domain", "text"} <= set(d) for d in docs)
