"""HTTP API: OpenAI-style completions and chat completions, streamed with Server-Sent Events.

uvicorn server.app:app --port 8000
open http://localhost:8000 for the chat demo
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from minivllm.engine import AsyncLLMEngine, EngineConfig, load_engine
from minivllm.sequence import SamplingParams

WEB = Path(__file__).resolve().parent.parent / "web"


def config_from_env() -> EngineConfig:
    d = EngineConfig()
    return EngineConfig(
        model=os.getenv("MODEL", d.model),
        scheduler=os.getenv("SCHEDULER", d.scheduler),
        max_batch_size=int(os.getenv("MAX_BATCH_SIZE", d.max_batch_size)),
        kv_cache_gb=float(os.getenv("KV_CACHE_GB", d.kv_cache_gb)),
        chunk_size=int(os.getenv("CHUNK_SIZE", d.chunk_size)),
        prefix_caching=os.getenv("PREFIX_CACHING", "0") == "1",
        kv_policy=os.getenv("KV_POLICY", d.kv_policy),
        device=os.getenv("DEVICE", d.device),
        dtype=os.getenv("DTYPE", d.dtype),
        max_model_len=int(os.getenv("MAX_MODEL_LEN", d.max_model_len)),
    )


class GenerationOptions(BaseModel):
    max_tokens: int = Field(256, ge=1, le=4096)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.95, gt=0.0, le=1.0)
    stream: bool = False
    ignore_eos: bool = False

    def sampling(self) -> SamplingParams:
        return SamplingParams(self.max_tokens, self.temperature, self.top_p, self.ignore_eos)


class CompletionRequest(GenerationOptions):
    prompt: str


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(GenerationOptions):
    messages: list[Message] = Field(min_length=1)


class Detokenizer:
    """Turns a growing list of token ids into text deltas.

    Decoding token by token breaks words and multi-byte characters, so we
    decode the whole output each time and emit only the new suffix, holding
    back an incomplete UTF-8 character until its last byte arrives.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.sent = 0

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent :], len(text)
        return delta


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = config_from_env()
    engine, tokenizer = load_engine(cfg)
    app.state.engine = AsyncLLMEngine(engine)
    app.state.tokenizer = tokenizer
    app.state.config = cfg
    app.state.engine.start()
    yield
    app.state.engine.shutdown()


app = FastAPI(title="Mini vLLM", lifespan=lifespan)


async def _generate(prompt_ids: list[int], opts: GenerationOptions) -> AsyncIterator[tuple[str, str | None, int]]:
    """Yields (text_delta, finish_reason, completion_tokens_so_far)."""
    detok = Detokenizer(app.state.tokenizer)
    n = 0
    async for ev in app.state.engine.generate(prompt_ids, opts.sampling()):
        n += 1
        yield detok.push(ev.token), (ev.seq.finish_reason if ev.finished else None), n


def _sse(obj) -> str:
    return f"data: {json.dumps(obj)}\n\n"


async def _respond(kind: str, prompt_ids: list[int], opts: GenerationOptions):
    limit = app.state.engine.engine.max_model_len
    if len(prompt_ids) >= limit:
        raise HTTPException(400, f"prompt is {len(prompt_ids)} tokens, the model's limit is {limit}")
    rid = f"{'chatcmpl' if kind == 'chat' else 'cmpl'}-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    model = app.state.config.model

    def choice(text: str, finish: str | None) -> dict:
        if kind == "chat":
            return {"index": 0, "delta": {"content": text}, "finish_reason": finish}
        return {"index": 0, "text": text, "finish_reason": finish}

    def usage(n: int) -> dict:
        return {"prompt_tokens": len(prompt_ids), "completion_tokens": n, "total_tokens": len(prompt_ids) + n}

    if opts.stream:
        obj = "chat.completion.chunk" if kind == "chat" else "text_completion"

        async def events():
            try:
                async for text, finish, n in _generate(prompt_ids, opts):
                    chunk = {
                        "id": rid,
                        "object": obj,
                        "created": created,
                        "model": model,
                        "choices": [choice(text, finish)],
                    }
                    if finish:
                        chunk["usage"] = usage(n)
                    yield _sse(chunk)
            except (ValueError, RuntimeError) as e:  # headers are already sent: report in-band
                yield _sse({"error": {"message": str(e)}})
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    parts, finish, n = [], None, 0
    try:
        async for text, finish, n in _generate(prompt_ids, opts):
            parts.append(text)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    text = "".join(parts)
    if kind == "chat":
        result = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}
        obj = "chat.completion"
    else:
        result, obj = {"index": 0, "text": text, "finish_reason": finish}, "text_completion"
    return {"id": rid, "object": obj, "created": created, "model": model, "choices": [result], "usage": usage(n)}


@app.post("/v1/completions")
async def completions(req: CompletionRequest):
    return await _respond("text", app.state.tokenizer(req.prompt).input_ids, req)


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    tok = app.state.tokenizer
    text = tok.apply_chat_template([m.model_dump() for m in req.messages], add_generation_prompt=True, tokenize=False)
    # Some chat templates already start with the BOS token; don't add a second one.
    has_bos = bool(tok.bos_token) and text.startswith(tok.bos_token)
    return await _respond("chat", tok(text, add_special_tokens=not has_bos).input_ids, req)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": app.state.config.model,
        "device": app.state.engine.engine.cache.device.type,
        "scheduler": app.state.config.scheduler,
        "chunk_size": app.state.config.chunk_size,
        "prefix_caching": app.state.config.prefix_caching,
        "kv_policy": app.state.config.kv_policy,
    }


@app.get("/stats")
async def stats():
    return app.state.engine.engine.snapshot()


@app.post("/stats/reset")
async def reset_stats():
    app.state.engine.engine.reset_stats()
    return {"ok": True}


TOPICS = [
    "the ocean",
    "a robot",
    "coffee",
    "the moon",
    "trains",
    "a library",
    "rain",
    "chess",
    "a volcano",
    "bees",
    "jazz",
    "a lighthouse",
    "snow",
    "a desert",
    "clocks",
    "a forest",
]


class BurstRequest(BaseModel):
    n: int = Field(16, ge=1, le=64)
    max_tokens: int = Field(96, ge=1, le=512)


@app.post("/demo/burst")
async def burst(req: BurstRequest):
    """Fire n chat requests at once from inside the server.

    Browsers open at most 6 connections per site, so the web demo cannot show
    a batch of 16 by itself. This endpoint does it server-side.
    """
    tok = app.state.tokenizer
    params = SamplingParams(max_tokens=req.max_tokens, temperature=0.8, top_p=0.95)

    async def one(i: int) -> int:
        msg = [{"role": "user", "content": f"Write a short poem about {TOPICS[i % len(TOPICS)]}."}]
        ids = tok(tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)).input_ids
        return sum([1 async for _ in app.state.engine.generate(ids, params)])

    t0 = time.perf_counter()
    counts = await asyncio.gather(*(one(i) for i in range(req.n)))
    secs = time.perf_counter() - t0
    return {
        "requests": req.n,
        "tokens": sum(counts),
        "seconds": round(secs, 2),
        "tokens_per_second": round(sum(counts) / secs, 1),
    }


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")
