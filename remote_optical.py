"""Opt-in isolated optical worker client. Only sends a normalized score PDF."""
import math
import os
import httpx

URL="https://nota-ai-optical-worker.onrender.com/v1/recognize"

def optical_worker_configured():
    return os.getenv("NOTA_ENABLE_OPTICAL_WORKER","false").lower()=="true" and bool(os.getenv("NOTA_OPTICAL_WORKER_TOKEN","").strip())

def validate_score(payload):
    if not isinstance(payload,dict):raise ValueError("optical_response_invalid")
    score=payload.get("score")
    if not isinstance(score,dict) or score.get("omr_engine")!="audiveris_local":
        raise ValueError("optical_engine_invalid")
    notes=score.get("notes");events=score.get("events")
    if not isinstance(notes,list) or not isinstance(events,list) or not 1<=len(notes)==len(events)<=12000:
        raise ValueError("optical_note_count_invalid")
    for n,e in zip(notes,events):
        if type(n) is not int or not 21<=n<=108 or not isinstance(e,dict) or e.get("midi")!=n:
            raise ValueError("optical_pitch_invalid")
        for field in ("onset_beats","duration_beats"):
            x=e.get(field)
            if type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=100000 or (field=="duration_beats" and not 0<x<=32):
                raise ValueError("optical_timing_invalid")
    if any(a["onset_beats"]>b["onset_beats"] for a,b in zip(events,events[1:])):
        raise ValueError("optical_event_order_invalid")
    warnings=score.get("warnings") or []
    if not isinstance(warnings,list):raise ValueError("optical_warnings_invalid")
    return {**score,"notes":notes,"events":events,"confidence":"low","needs_review":True,"incomplete":True,
            "omr_engine":"audiveris_remote","transcription_status":"estimated_unverified",
            "timing_status":"estimated_from_omr","stop_reason":"optical_transcription_requires_review",
            "warnings":sorted(set([w[:100] for w in warnings if isinstance(w,str)]+["optical_transcription_requires_review","rhythm_not_validated"]))}

async def read_remote_pdf(pdf_bytes,timeout=80,client=None):
    if not optical_worker_configured():raise RuntimeError("optical_worker_disabled")
    if not pdf_bytes.startswith(b"%PDF-") or len(pdf_bytes)>16*1024*1024:
        raise ValueError("optical_pdf_limit")
    async def request(c):
        async with c.stream("POST",URL,content=pdf_bytes,headers={
            "Authorization":"Bearer "+os.environ["NOTA_OPTICAL_WORKER_TOKEN"].strip(),
            "Content-Type":"application/pdf"},timeout=max(1,min(110,timeout)),follow_redirects=False) as r:
            if r.status_code!=200:raise RuntimeError("optical_worker_http_"+str(r.status_code))
            raw=bytearray()
            async for b in r.aiter_bytes():
                raw.extend(b)
                if len(raw)>4*1024*1024:raise ValueError("optical_response_limit")
        import json
        return validate_score(json.loads(raw))
    if client is not None:return await request(client)
    async with httpx.AsyncClient() as c:return await request(c)
