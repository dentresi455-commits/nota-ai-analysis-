"""Isolated, authenticated optical score worker; no external AI or user database."""
import asyncio
from collections import Counter
from contextlib import asynccontextmanager
import hmac
import logging
import os
from pathlib import Path
import time
from fastapi import FastAPI, HTTPException, Request
from score_sources import audiveris_binary, read_optical_pdf

LOG=logging.getLogger("uvicorn.error")
MAX_PDF=16*1024*1024
LOCK=asyncio.Lock()
STATE={"ready":False,"smoke":"pending"}

def check_fixture():
    from benchmark_optical_pdf import EXPECTED
    start=time.monotonic()
    result=read_optical_pdf(Path("/opt/nota-fixture/score.pdf").read_bytes(),timeout=115)
    actual=[(e["midi"],round(e["onset_beats"],4),round(e["duration_beats"],4)) for e in result["events"]]
    matches=sum((Counter(p[0] for p in EXPECTED)&Counter(p[0] for p in actual)).values())
    exact=sum((Counter(EXPECTED)&Counter(actual)).values())
    return {"ready":matches>=12 and len(actual)<=2*len(EXPECTED),"smoke":"completed",
            "expected_notes":len(EXPECTED),"recognized_notes":len(actual),
            "pitch_multiset_matches":matches,"exact_events":exact,
            "seconds":round(time.monotonic()-start,2)}

async def smoke():
    async with LOCK:
        try:
            STATE.update(await asyncio.to_thread(check_fixture))
        except Exception as ex:
            STATE.update(ready=False,smoke="failed",error=type(ex).__name__)
        LOG.info("NOTA_OPTICAL_WORKER_SMOKE %s",STATE)

@asynccontextmanager
async def lifespan(app):
    task=asyncio.create_task(smoke())
    yield
    task.cancel()

app=FastAPI(title="Nota Optical Worker",version="1.0",lifespan=lifespan,
            docs_url=None,redoc_url=None,openapi_url=None)

@app.get("/health")
def health():
    return {"status":"ok","engine":"audiveris-5.7.0","configured":bool(audiveris_binary() and os.getenv("NOTA_OPTICAL_WORKER_TOKEN")),**STATE}

@app.post("/v1/recognize")
async def recognize(request:Request):
    token=os.getenv("NOTA_OPTICAL_WORKER_TOKEN","")
    provided=request.headers.get("authorization","")
    if not token or not hmac.compare_digest(provided.encode(),("Bearer "+token).encode()):
        raise HTTPException(401,"unauthorized")
    if not STATE.get("ready") or LOCK.locked():
        raise HTTPException(503,"optical_busy_or_not_ready",headers={"Retry-After":"10"})
    async with LOCK:
        body=bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk)>MAX_PDF:raise HTTPException(413,"pdf_size_limit")
            body.extend(chunk)
        if not body.startswith(b"%PDF-"):raise HTTPException(422,"pdf_required")
        try:
            result=await asyncio.to_thread(read_optical_pdf,bytes(body),timeout=110)
        except ValueError:
            raise HTTPException(422,"unsupported_score") from None
        except Exception as ex:
            LOG.warning("NOTA_OPTICAL_WORKER_FAILED %s",type(ex).__name__)
            raise HTTPException(502,"optical_read_failed") from None
        LOG.info("NOTA_OPTICAL_WORKER_RESULT notes=%d",len(result.get("notes") or []))
        return {"score":result}
