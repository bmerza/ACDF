"""Server FastAPI: API + SSE + dashboard static."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import HOST, PORT, WEB
from .events import sse_frame
from .runtime import Runtime

runtime = Runtime()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await runtime.start()
    yield


app = FastAPI(title="ACDF — Adaptive Cognitive Distillation Framework", lifespan=lifespan)

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@app.get("/api/state")
async def api_state():
    return runtime.state()


@app.get("/api/index")
async def api_index():
    return {
        "tree": runtime.index.tree,
        "clusters": runtime.index.data.get("clusters", []),
        "meta": runtime.index.data.get("meta", {}),
        "graph": runtime.index_graph(),
    }


@app.get("/api/index/node/{node_id}")
async def api_index_node(node_id: str):
    node = runtime.index_node(node_id)
    if node is None:
        return JSONResponse({"error": f"Unknown index node: {node_id}"}, status_code=404)
    return node


@app.post("/api/index/rebuild")
async def api_index_rebuild(body: dict | None = None):
    try:
        force = bool((body or {}).get("force", True))
        return await runtime.rebuild_index(force=force)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.get("/events")
async def api_events(request: Request):
    queue = runtime.bus.subscribe()

    async def stream():
        snapshot = {
            "id": 0,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "type": "snapshot",
            "payload": runtime.state(),
        }
        yield sse_frame(snapshot)
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                yield sse_frame(event)
        finally:
            runtime.bus.unsubscribe(queue)

    return StreamingResponse(stream(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/experts/select")
async def api_select(body: dict):
    try:
        return await runtime.select(body.get("domain", ""))
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/experts/compose")
async def api_compose(body: dict):
    try:
        return await runtime.compose(body.get("ids", []), body.get("weights"),
                                     body.get("name"))
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/experts/{expert_id}/tune")
async def api_tune(expert_id: str):
    try:
        return await runtime.tune(expert_id)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/correct")
async def api_correct(body: dict):
    return await runtime.correct(
        body.get("domain", ""), body.get("prompt", ""), body.get("correction", "")
    )


@app.post("/api/mode")
async def api_mode(body: dict):
    try:
        return await runtime.set_mode(body.get("mode", "Natural"))
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/settings")
async def api_settings(body: dict):
    try:
        return await runtime.update_settings(body)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=400)


FULL_MAGICODER = {"magicoder-local", "magicoder-python", "magicoder-rust"}


@app.post("/api/evaluate/stop")
async def api_evaluate_stop():
    return await runtime.stop_evaluate()


@app.post("/api/evaluate")
async def api_evaluate(body: dict | None = None):
    try:
        payload = body or {}
        dataset = payload.get("dataset")
        chosen = dataset or runtime.settings["eval_dataset"]
        background = payload.get("background")
        if background is None:
            background = chosen in FULL_MAGICODER
        result = await runtime.evaluate(dataset, bool(background))
        if not background and "error" in result:
            return JSONResponse(result, status_code=400)
        return result
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/chat")
async def api_chat(body: dict):
    async def stream():
        try:
            async for event in runtime.chat(
                body.get("domain", ""), body.get("mode", "Natural"),
                body.get("message", "")
            ):
                yield sse_frame(event)
        except Exception as exc:  # noqa: BLE001
            yield sse_frame({"id": -1, "ts": "", "type": "error",
                             "payload": {"message": str(exc)}})

    return StreamingResponse(stream(), media_type="text/event-stream", headers=SSE_HEADERS)


app.mount("/", StaticFiles(directory=str(WEB), html=True), name="web")


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
