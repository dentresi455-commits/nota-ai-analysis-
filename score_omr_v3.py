"""NOTA AI photo-aware score OMR v3 (staging candidate).

A backwards-compatible, page-wise optical music recognition reader.
No scores are invented, and uncertain scans are flagged for manual review.
It is NOT a complete background-job queue, nor a verified music transcription model.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import os
import re
import random
from typing import Any

import fitz
from photo_preprocessing import prepare_pdf_page, crop_systems
import httpx
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from fastapi import HTTPException

MAX_PAGES = 48
MAX_NOTES = 12000
MAX_PAGE_PIXELS = 7_000_000
MAX_PDF_BYTES = 32 * 1024 * 1024
MAX_PAGE_AI_ATTEMPTS = 2
MAX_SYSTEMS_PER_PAGE = 12

# Bounded synchronous preview. Large scores need a durable background job queue.
# Do not increase the timeout beyond the calling frontend/proxy's limit.
def _bounded_int(name, default, low, high):
    try:
        return max(low, min(high, int(os.getenv(name, str(default)))))
    except (TypeError, ValueError):
        return default


# Keep the previous default for compatibility with the synchronous web proxy.
# Direct staging tests can explicitly request a larger budget, up to 240s.
OMR_TOTAL_TIMEOUT_SECONDS = _bounded_int("NOTA_OMR_TOTAL_TIMEOUT_SECONDS", 52, 30, 240)
OMR_REQUEST_TIMEOUT_SECONDS = _bounded_int("NOTA_OMR_REQUEST_TIMEOUT_SECONDS", 20, 8, 45)
OMR_FALLBACK_TIMEOUT_SECONDS = _bounded_int("NOTA_OMR_FALLBACK_TIMEOUT_SECONDS", 15, 5, 45)
OMR_CONCURRENT_SYSTEMS = 1

PROMPT = """You are a careful optical music transcription specialist.
Transcribe ONE page of a conventional printed music score from left to right,
system by system, in written order. Only transcribe the principal monophonic
melody; do not invent illegible notes. Pay attention to clefs, key signatures,
accidentals that persist through a bar, octave positions, rests, note durations,
dots, ties, pickup bars, barlines and time signatures. Tied notes must be
combined, not counted as an extra attack. Return JSON only:
{"events":[{"midi":60,"onset_beats":0,"duration_beats":1,"bar":1}],
 "confidence":"high", "needs_review":false, "warnings":[]}
MIDI 21-108. Onset and duration are measured in quarter-note beats.
The first notated attack on THIS page is onset 0; use positions relative to
THIS page; bar numbers start at 1 on each page. If rhythmic values are not
readable but note pitches are, return {"notes":[60,62],"events":[],
"confidence":"low","needs_review":true,"warnings":["rhythm_unreadable"]}.
For unreadable pages return empty notes/events and confidence low.
Do NOT guess the notes. If this is tablature, alternative tuning or multi-voice
notation rather than a standard monophonic five-line staff, set needs_review true.
If a tie continues across the page break, include "page_boundary_tie" in warnings.
For DUTOR notation with a conventional five-line staff: notes are placed on the
staff; the printed digits 1, 2, 3 and technique symbols ABOVE the notes are
FINGERINGS/ARTICULATION, NOT pitches or notes. Do not transcribe finger numbers
as pitch values or extra notes. Ignore pen circles and handwritten annotations.
If two notes form a chord, do not silently invent a single melodic note;
set needs_review true and warn "polyphony" or "chord_not_supported".
If the score has repeats, da capo, dal segno or volta markers, do NOT expand
them without structural verification; record a warning "repeat_structure".
Do not infer actual concert tuning of a transposing dutor from the staff alone.
Before returning, check the clef and key signature, count printed note attacks
across every visible measure, and verify that the first and last readable notes
are included. Keep repeats and uncertain ties flagged; never fill a gap with a
plausible invented note. If the crop is unreadable or appears incomplete,
flag needs_review and add a warning; do not claim a complete verified reading.

"""


def _image_from_page(page: fitz.Page) -> Image.Image:
    # Render above former 1.5x raster quality while bounding memory.
    scale = min(2.4, math.sqrt(MAX_PAGE_PIXELS / max(1.0, page.rect.width * page.rect.height)))
    scale = max(1.0, scale)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False, colorspace=fitz.csRGB)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return img.convert("RGB")


def _diagnose_image(img: Image.Image) -> list[str]:
    """Heuristic warnings; these do not imply a fabricated confidence score."""
    gray = ImageOps.grayscale(img)
    small = gray.copy()
    small.thumbnail((1000, 1200))
    sample = np.asarray(small, dtype=np.float32)
    warnings = []
    if min(img.size) < 900:
        warnings.append("low_resolution")
    if sample.shape[0] > 3 and sample.shape[1] > 3:
        gradient = np.abs(sample[1:] - sample[:-1]).mean() + np.abs(sample[:, 1:] - sample[:, :-1]).mean()
        if gradient < 4.0:
            warnings.append("low_detail_or_blurry_scan")
    if (sample < 80).mean() < .001:
        warnings.append("few_visible_symbols")
    return warnings


def _deskew_if_justified(img: Image.Image) -> Image.Image:
    """Conservative horizontal-staff deskew for slightly tilted camera images.

    Only changes orientation if the darkness projection of the aligned page
    improves markedly. Does not fix perspective distortion or curled paper.
    """
    test = ImageOps.grayscale(img)
    test.thumbnail((850, 1100))
    def concentration(view: Image.Image) -> float:
        array = np.asarray(view, dtype=np.float32)
        # Avoid border artifacts, especially white wedges after rotation.
        h, w = array.shape
        middle = array[h//12:h*11//12, w//12:w*11//12]
        rows = (middle < 155).mean(axis=1)
        # Concentrated dark horizontal staff lines yield peaked row sums.
        return float(np.square(rows).sum())
    baseline = concentration(test)
    best_angle, best_score = 0.0, baseline
    if baseline < 0.1:
        return img
    for angle in (-2.5,-2.0,-1.5,-1.0,-0.5,0.5,1.0,1.5,2.0,2.5):
        rotated = test.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
        candidate = concentration(rotated)
        if candidate > best_score:
            best_score, best_angle = candidate, angle
    if best_angle and best_score > baseline * 1.13:
        return img.rotate(best_angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255,255,255))
    return img


def _improve_image(img: Image.Image) -> Image.Image:
    """Non-destructive enhancement used on retry, original is first pass."""
    # autocontrast often improves gray/yellowish smartphone photographs
    img = _deskew_if_justified(img)
    gray = ImageOps.autocontrast(ImageOps.grayscale(img), cutoff=1)
    gray = ImageEnhance.Contrast(gray).enhance(1.25)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1.25, percent=145, threshold=3))
    return gray.convert("RGB")


def _to_png_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _valid_midi(value: Any) -> bool:
    return type(value) is int and 21 <= value <= 108


def _validated_page(data: Any, page_number: int) -> dict:
    if not isinstance(data, dict):
        raise ValueError("not_json_object")
    events_raw = data.get("events", [])
    if not isinstance(events_raw, list):
        raise ValueError("events_not_array")
    events = []
    for e in events_raw:
        if not isinstance(e, dict):
            raise ValueError("event_not_object")
        midi, onset, duration, bar = e.get("midi"), e.get("onset_beats"), e.get("duration_beats"), e.get("bar", 1)
        if (not _valid_midi(midi) or type(onset) not in (float, int)
            or type(duration) not in (float, int) or type(bar) is not int
            or not math.isfinite(onset) or not math.isfinite(duration)
            or onset < 0 or duration <= 0 or duration > 32 or not 1 <= bar <= 500):
            raise ValueError("invalid_event")
        events.append({"midi":midi,"onset_beats":float(onset),"duration_beats":float(duration),"bar":bar})
    if any(events[i]["onset_beats"] < events[i - 1]["onset_beats"] for i in range(1, len(events))):
        raise ValueError("unsorted_events")
    raw_notes = data.get("notes", None)
    if raw_notes is None:
        notes = [e["midi"] for e in events]
    elif isinstance(raw_notes, list) and all(_valid_midi(n) for n in raw_notes):
        notes = raw_notes
    else:
        raise ValueError("invalid_notes")
    if events and notes != [e["midi"] for e in events]:
        raise ValueError("pitches_do_not_match_events")
    if not notes:
        raise ValueError("no_reliable_notes")
    if len(notes) > MAX_NOTES:
        raise ValueError("too_many_notes")
    confidence = str(data.get("confidence", "low")).lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"
    warnings = data.get("warnings", [])
    if not isinstance(warnings, list):
        warnings = []
    warnings = [str(x)[:100] for x in warnings[:12]]
    needs_review = bool(data.get("needs_review", False)) or confidence != "high" or not events
    return {"page":page_number,"notes":notes,"events":events,"confidence":confidence,
            "needs_review":needs_review,"warnings":warnings}


# The existing Nota AI Vercel project owns this HTTPS endpoint and already
# authenticates server-to-server requests using the same analysis token.
# The destination is fixed so that credentials cannot follow an uploaded URL.
_OMR_BRIDGE_URL = "https://notai.uz/api/nota-omr-bridge"

def omr_bridge_configured():
    return (os.getenv("NOTA_ENABLE_VISION_FALLBACK", "false").lower()=="true"
            and os.getenv("NOTA_ENABLE_OMR_BRIDGE", "false").lower()=="true"
            and bool(os.getenv("NOTA_API_TOKEN","").strip()))

async def _bridge_read(img, instruction, page_number, client, failed_reason):
    if not omr_bridge_configured():
        return None
    try:
        image64=_to_png_base64(img)
        if len(image64)>3*1024*1024-12000:
            logging.getLogger(__name__).warning("NOTA_OMR_BRIDGE_SKIPPED image_too_large")
            return None
        response=await client.post(
            _OMR_BRIDGE_URL,
            headers={"Authorization":"Bearer "+os.environ["NOTA_API_TOKEN"].strip()},
            json={"image_base64":image64,"instruction":instruction},
            timeout=38,
            follow_redirects=False,
        )
        if response.status_code!=200:
            logging.getLogger(__name__).warning("NOTA_OMR_BRIDGE_HTTP status=%d",response.status_code)
            return None
        result=_validated_page(response.json()["result"],page_number)
        result["confidence"]="low"
        result["needs_review"]=True
        result["warnings"]=list(dict.fromkeys([*result["warnings"],
            "vision_fallback_used_vercel_openrouter",failed_reason,
            "fallback_requires_teacher_review"]))
        logging.getLogger(__name__).info("NOTA_OMR_BRIDGE_OK notes=%d",len(result["notes"]))
        return result
    except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
        logging.getLogger(__name__).warning("NOTA_OMR_BRIDGE_FAILED")
        return None

# NOTA_OMR_FALLBACK_V2: opt-in independent vision fallback for provider failures.
# Third-party requests MUST be explicitly enabled in Render staging. Provider
# keys and model IDs must be configured there; no credentials are embedded here.
async def _optional_vision_fallback(img: Image.Image, instruction: str,
                                    page_number: int, client: httpx.AsyncClient,
                                    failed_reason: str) -> dict | None:
    if os.getenv("NOTA_ENABLE_VISION_FALLBACK", "false").lower() != "true":
        return None
    bridge_result = await _bridge_read(img, instruction, page_number, client, failed_reason)
    if bridge_result is not None:
        return bridge_result
    data_url = None
    content = None
    # Encode only if a configured provider is actually available.
    # This avoids CPU work on every failed Gemini call.
    providers = [
        ("openrouter", "OPENROUTER_API_KEY", "NOTA_OPENROUTER_VISION_MODEL",
         "https://openrouter.ai/api/v1/chat/completions"),
        ("groq", "GROQ_API_KEY", "NOTA_GROQ_VISION_MODEL",
         "https://api.groq.com/openai/v1/chat/completions"),
    ]
    for name, key_env, model_env, url in providers:
        api_key, model = os.getenv(key_env, "").strip(), os.getenv(model_env, "").strip()
        # Never guess a provider/model.  Skip unavailable or improperly configured.
        if not api_key or not model or len(model) > 150 or not re.fullmatch(r"[a-zA-Z0-9_.:/-]+", model):
            continue
        if content is None:
            data_url = "data:image/png;base64," + _to_png_base64(img)
            content = [
                {"type": "text", "text": instruction},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
        try:
            response = await client.post(
                url,
                headers={"Authorization": "Bearer " + api_key,
                         "Content-Type": "application/json"},
                json={"model": model,
                      "messages": [{"role": "user", "content": content}],
                      "temperature": 0, "max_tokens": 4096},
                timeout=OMR_FALLBACK_TIMEOUT_SECONDS,
            )
            # Fail closed for auth, unsupported model, quota or provider outage.
            if response.status_code != 200:
                continue
            payload = response.json()
            choice = payload["choices"][0]
            # A token-limited or filtered result may be incomplete even if it parses.
            if choice.get("finish_reason") not in (None, "stop"):
                continue
            message = choice["message"]["content"]
            if isinstance(message, list):
                message = "".join(p.get("text", "") for p in message if isinstance(p, dict))
            if not isinstance(message, str):
                continue
            clean = message.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            result = _validated_page(json.loads(clean), page_number)
            result["confidence"] = "low"
            result["needs_review"] = True
            result["warnings"] = list(dict.fromkeys([
                *result["warnings"], "vision_fallback_used_" + name,
                failed_reason, "fallback_requires_teacher_review",
            ]))
            return result
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
            continue
    return None


def _gemini_error_category(response):
    """Classify an upstream error without exposing provider text or credentials."""
    try:
        err = response.json().get("error", {})
        details = err.get("details", [])
        reasons = {d.get("reason") for d in details if isinstance(d, dict) and isinstance(d.get("reason"), str)}
        message = str(err.get("message", "")).lower()
    except (ValueError, TypeError, AttributeError):
        return "request_rejected"
    if "API_KEY_INVALID" in reasons or "api key not valid" in message or "invalid api key" in message:
        return "invalid_key"
    if reasons.intersection({"API_KEY_SERVICE_BLOCKED", "API_KEY_HTTP_REFERRER_BLOCKED", "API_KEY_IP_ADDRESS_BLOCKED"}):
        return "key_restricted"
    if "location is not supported" in message or "user location" in message:
        return "region_unsupported"
    if "billing" in message or "precondition" in message:
        return "billing_or_precondition"
    if "model" in message and ("not found" in message or "not supported" in message):
        return "model_unsupported"
    if any(x in message for x in ("generationconfig", "generation_config", "responsemimetype", "response_mime_type", "temperature", "thinking", "maxoutputtokens", "unknown name", "invalid json payload")):
        return "request_options"
    return "request_rejected"


async def _gemini_page(img: Image.Image, *, page_number: int, exercise: int | None,
                       client: httpx.AsyncClient, alternate: Image.Image | None = None,
                       require_second_pass: bool = False, system: int | None = None,
                       provider_state: dict | None = None) -> dict:
    """Read one cropped staff; provider errors are explicit and never become scores."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    backup_model = os.getenv("GEMINI_BACKUP_MODEL", "").strip()
    backup_key = os.getenv("GEMINI_BACKUP_API_KEY", "").strip()
    active_key = key or backup_key
    compatibility_retry = False
    overloaded = False
    instruction = PROMPT
    if system is not None:
        instruction += f"\nThis image is a crop of staff system {system}. Read only visible notes, use local onset 0 and local bar numbering; do not reconstruct other systems."
    if exercise is not None:
        instruction += f"\nOnly exercise number {exercise}; ignore other exercises."
    # A permanent regional rejection affects the remaining crops of this request.
    # Only use an explicitly configured fallback; never bypass provider restrictions.
    config_error = (provider_state or {}).get("gemini_disabled_reason")
    if config_error:
        result = await _optional_vision_fallback(img, instruction, page_number, client, config_error)
        if result is not None:return result
        raise HTTPException(status_code=502, detail=config_error)
    if not active_key:
        config_error = "gemini_key_missing"
    elif not re.fullmatch(r"gemini-[a-zA-Z0-9_.-]+", model):
        config_error = "gemini_model_invalid"
    elif backup_model and not re.fullmatch(r"gemini-[a-zA-Z0-9_.-]+", backup_model):
        config_error = "gemini_backup_model_invalid"
    if config_error:
        result = await _optional_vision_fallback(img, instruction, page_number, client, config_error)
        if result is not None:
            return result
        raise HTTPException(status_code=503, detail=config_error)
    last_reason = "invalid_response"
    retryable_upstream_failure = False
    first_valid = None
    retry_happened = False

    for attempt in range(MAX_PAGE_AI_ATTEMPTS):
        active_model = backup_model if overloaded and backup_model else model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{active_model}:generateContent"
        render = img if attempt == 0 else (alternate if alternate is not None else _improve_image(img))
        payload = {
            "contents": [{"parts": [
                {"text": instruction},
                {"inlineData": {"mimeType": "image/png", "data": _to_png_base64(render)}}
            ]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "maxOutputTokens": 4096}
        }
        if compatibility_retry:
            # The instruction itself still explicitly requests JSON.
            payload.pop("generationConfig", None)
        try:
            response = await client.post(url, headers={"x-goog-api-key": active_key}, json=payload)
            if response.status_code == 400:
                category = _gemini_error_category(response)
                logging.getLogger(__name__).warning("NOTA_OMR_GEMINI_400 category=%s", category)
                last_reason = "gemini_400_" + category
                if category == "region_unsupported" and provider_state is not None:
                    provider_state["gemini_disabled_reason"] = last_reason
                if first_valid is None and attempt + 1 < MAX_PAGE_AI_ATTEMPTS:
                    if category in ("invalid_key", "key_restricted", "billing_or_precondition") and backup_key and backup_key != active_key:
                        active_key = backup_key
                        overloaded = True
                        retry_happened = True
                        continue
                    if category == "model_unsupported" and backup_model and backup_model != active_model:
                        overloaded = True
                        retry_happened = True
                        continue
                    if category in ("request_options", "request_rejected") and not compatibility_retry:
                        compatibility_retry = True
                        retry_happened = True
                        continue
                raise HTTPException(status_code=502, detail=last_reason)
            if response.status_code in (401, 403) and first_valid is None and attempt + 1 < MAX_PAGE_AI_ATTEMPTS and backup_key and backup_key != active_key:
                active_key = backup_key
                overloaded = True
                retry_happened = True
                continue
            if response.status_code == 404 and first_valid is None and attempt + 1 < MAX_PAGE_AI_ATTEMPTS and backup_model and backup_model != active_model:
                overloaded = True
                retry_happened = True
                continue
            if response.status_code in (401, 403):
                raise HTTPException(status_code=502, detail="gemini_key_not_authorized")
            if response.status_code == 404:
                raise HTTPException(status_code=502, detail="gemini_model_not_found")
            if response.status_code == 429:
                # Avoid burning quota with an immediate storm of retries.
                raise HTTPException(status_code=503, detail="gemini_rate_limited")
            if response.status_code in (408, 500, 502, 503, 504):
                last_reason = f"gemini_upstream_{response.status_code}"
                retryable_upstream_failure = True
                retry_happened = True
                overloaded = response.status_code in (500, 502, 503, 504)
                if attempt + 1 < MAX_PAGE_AI_ATTEMPTS:
                    # Backoff with jitter; stay inside the caller's hard deadline.
                    await asyncio.sleep(min(4.0, 1.2 * (2 ** attempt)) + random.random() * 0.25)
                continue
            if response.status_code != 200:
                raise HTTPException(status_code=502, detail=f"gemini_unexpected_http_{response.status_code}")
            body = response.json()
            candidate = body["candidates"][0]
            if candidate.get("finishReason") not in (None, "STOP"):
                raise ValueError("gemini_incomplete_response")
            response_text = "".join(p.get("text", "") for p in candidate["content"]["parts"])
            try:
                obj = json.loads(response_text)
            except json.JSONDecodeError:
                clean = response_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                obj = json.loads(clean)
            result = _validated_page(obj, page_number)
            if retry_happened:
                result["warnings"].append("gemini_retry_recovered")
                result["needs_review"] = True
                result["confidence"] = "low"
            if first_valid is None:
                first_valid = result
                if result["confidence"] == "high" and not result["needs_review"]:
                    if require_second_pass:
                        # Manual annotations need review, but never force a
                        # duplicate model call when the first reading is clear.
                        result["warnings"].append("annotation_recheck_deferred")
                        result["needs_review"] = True
                        result["confidence"] = "medium"
                    return result
                continue
            if (result["notes"] != first_valid["notes"] or
                result.get("events") != first_valid.get("events")):
                first_valid["warnings"].append("omr_pass_disagreement")
                first_valid["needs_review"] = True
                first_valid["confidence"] = "low"
                return first_valid
            chosen = result if result["confidence"] == "high" and result["events"] else first_valid
            chosen["warnings"].append("confirmed_pitch_sequence_by_second_pass")
            chosen["needs_review"] = bool(first_valid["needs_review"] or result["needs_review"])
            return chosen
        except HTTPException as error:
            # Do not retry unauthorized/quota-limited Gemini. Preserve any
            # valid first reading and clearly mark the failed verification.
            if first_valid is not None:
                first_valid["warnings"].append("recheck_unavailable_" + str(error.detail))
                first_valid["needs_review"] = True
                first_valid["confidence"] = "low"
                return first_valid
            result = await _optional_vision_fallback(img, instruction, page_number, client, str(error.detail))
            if result is not None:
                return result
            raise
        except (httpx.TimeoutException, httpx.TransportError):
            last_reason = "gemini_timeout_or_network"
            retryable_upstream_failure = True
            retry_happened = True
        except (json.JSONDecodeError, ValueError, KeyError, IndexError, TypeError):
            last_reason = "gemini_invalid_response"
            retry_happened = True

    if first_valid is not None:
        first_valid["warnings"].append("recheck_unavailable_" + last_reason)
        first_valid["needs_review"] = True
        first_valid["confidence"] = "low"
        return first_valid
    if retryable_upstream_failure or last_reason == "gemini_invalid_response":
        backup_result = await _optional_vision_fallback(
            img, instruction, page_number, client, last_reason)
        if backup_result is not None:
            return backup_result
    raise HTTPException(status_code=502, detail=f"gemini_omr_failed_{last_reason}")


def _join_pages(pages: list[dict]) -> dict:
    """Join page-relative timing; mark ambiguous boundaries for review."""
    if not pages:
        raise ValueError("no_pages")
    notes: list[int] = []
    events: list[dict] = []
    metadata: list[dict] = []
    beat_offset = 0.0
    bar_offset = 0
    timing_complete = True
    for p in pages:
        page_notes = p["notes"]
        if len(notes) + len(page_notes) > MAX_NOTES:
            raise HTTPException(status_code=413, detail="Too many notes; use smaller batches")
        notes.extend(page_notes)
        warnings = list(p.get("warnings", []))
        if not p["events"]:
            timing_complete = False
        else:
            for e in p["events"]:
                events.append({"midi": e["midi"], "onset_beats": round(beat_offset + e["onset_beats"],4),
                               "duration_beats": round(e["duration_beats"],4), "bar":bar_offset + e["bar"]})
            beat_offset += max(e["onset_beats"]+e["duration_beats"] for e in p["events"])
            bar_offset += max(e["bar"] for e in p["events"])
        if p["page"] > 1:
            warnings.append("review_cross_page_bar_or_tie")
        metadata.append({"page":p["page"],"note_count":len(page_notes),"confidence":p["confidence"],
                         "needs_review":p["needs_review"] or bool(warnings),"warnings":warnings})
    confidence = "high" if all(p["confidence"]=="high" and not p["needs_review"] and not p["warnings"] for p in pages) else "low"
    # Notation OMR is estimated, never independent teacher-validated evidence.
    return {"notes":notes,"events":events if timing_complete else [],
            "confidence":confidence,
            "timing_status":"estimated_from_omr" if timing_complete else "not_available",
            "pages":metadata,"page_count":len({p["page"] for p in pages}),
            "needs_review":any(p["needs_review"] for p in metadata),
            "transcription_status":"estimated_unverified"}


async def pdf_to_notes(data: bytes, exercise: int | None = None, *, on_progress=None, deadline=None) -> dict:
    """Bounded, concurrent per-system OMR for synchronous staging requests.

    Per-page order is preserved, even when Gemini calls finish out of order.
    Retain the contiguous, successfully read prefix, never invent missing notes.
    Optional checkpoint callback receives actual completed systems only.
    """
    if not isinstance(data, bytes) or len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF too large")
    if not data.startswith(b"%PDF"):
        raise HTTPException(status_code=415, detail="PDF expected")
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as ex:
        raise HTTPException(status_code=422, detail="Invalid PDF") from ex
    try:
        if doc.needs_pass:
            raise HTTPException(status_code=422, detail="Encrypted PDF unsupported")
        if not 1 <= len(doc) <= MAX_PAGES:
            raise HTTPException(status_code=413, detail=f"PDF must have 1..{MAX_PAGES} pages")

        chunks: list[dict] = []
        summaries: list[dict] = []
        provider_state = {}
        limit = asyncio.Semaphore(OMR_CONCURRENT_SYSTEMS)
        max_conn = httpx.Limits(max_connections=OMR_CONCURRENT_SYSTEMS,
                                max_keepalive_connections=OMR_CONCURRENT_SYSTEMS)
        request_timeout = httpx.Timeout(OMR_REQUEST_TIMEOUT_SECONDS, connect=8.0)

        async def read_one(*, original_crop, cleaned_crop, page_idx, system_idx,
                           page_warnings, total_systems, client):
            async with limit:
                p = await _gemini_page(
                    original_crop, page_number=page_idx + 1, exercise=exercise,
                    client=client,
                    alternate=cleaned_crop if "colored_handwritten_annotations_detected" in page_warnings else None,
                    require_second_pass="colored_handwritten_annotations_detected" in page_warnings,
                    system=system_idx if total_systems > 1 else None,
                    provider_state=provider_state,
                )
            p["system"] = system_idx
            p["warnings"] = list(dict.fromkeys([*p.get("warnings", []), *page_warnings]))
            p["needs_review"] = p["needs_review"] or bool(page_warnings)
            if system_idx > 1:
                p["warnings"].append("review_cross_system_bar_or_tie")
                p["needs_review"] = True
            return p

        def snapshot(partial, reason=None):
            combined = _join_pages(chunks)
            combined["pages"] = list(summaries)
            combined["staff_system_count"] = len(chunks)
            combined["omr_engine"] = "photo-aware-system-v3"
            combined["omr_version"] = "3.3"
            combined["needs_review"] = True
            combined["transcription_status"] = "estimated_unverified"
            combined["incomplete"] = partial
            combined["total_pages"] = len(doc)
            if reason:
                combined["stop_reason"] = reason
            return combined

        try:
            seconds = OMR_TOTAL_TIMEOUT_SECONDS
            if deadline is not None:
                seconds = min(seconds, max(0, deadline - asyncio.get_running_loop().time()))
            async with asyncio.timeout(seconds):
                async with httpx.AsyncClient(timeout=request_timeout, limits=max_conn) as client:
                    for page_idx in range(len(doc)):
                        prepared = prepare_pdf_page(doc[page_idx])
                        original_crops = crop_systems(prepared, "original")
                        cleaned_crops = (crop_systems(prepared, "ink_suppressed")
                                         if "colored_handwritten_annotations_detected" in prepared.warnings
                                         else original_crops)
                        if len(original_crops) != len(cleaned_crops):
                            raise HTTPException(status_code=422, detail="omr_staff_crop_mismatch")
                        if not original_crops:
                            raise HTTPException(status_code=422, detail="omr_no_staff_detected")
                        if len(original_crops) > MAX_SYSTEMS_PER_PAGE:
                            raise HTTPException(status_code=413, detail="Too many staff systems on a page")
                        page_warnings = list(prepared.warnings)
                        # Local pitch-only reading is deliberately narrow. A whole
                        # single-page score must pass every staff check before use;
                        # never infer a later system's key from a failed earlier one.
                        if (len(doc) == 1 and exercise is None and prepared.orientation_degrees == 0
                            and prepared.staff_systems and "colored_handwritten_annotations_detected" not in page_warnings
                            and os.getenv("NOTA_LOCAL_OMR_ENABLED", "true").lower() == "true"):
                            try:
                                from local_staff_omr import read_simple_staff
                                local = [read_simple_staff(crop) for crop in original_crops]
                            except Exception as ex:
                                logging.getLogger(__name__).warning("NOTA_LOCAL_OMR_REJECTED %s", type(ex).__name__)
                                local = []
                            if len(local) == len(original_crops) and all(local):
                                for idx, pitches in enumerate(local):
                                    chunks.append({"page": 1, "system": idx+1, "notes": pitches,
                                        "events": [], "confidence": "low", "needs_review": True,
                                        "warnings": ["local_geometric_pitch_estimate", "rhythm_unreadable", "teacher_review_required"]})
                                summaries.append({"page": 1, "systems": len(local), "orientation_degrees_ccw": 0,
                                    "rotation_confidence": prepared.rotation_confidence,
                                    "warnings": ["local_geometric_pitch_estimate"], "annotation_fraction": 0})
                                result = snapshot(True, "local_pitch_only_unverified")
                                result["omr_engine"] = "local-geometric-pitch-v1"
                                result["omr_version"] = "1.0"
                                logging.getLogger(__name__).info("NOTA_LOCAL_OMR_ESTIMATE notes=%d systems=%d",
                                    sum(map(len, local)), len(local))
                                if on_progress is not None:
                                    on_progress(result)
                                return result
                        # Process one system at a time and commit its result immediately.
                        # No completed system is discarded when a subsequent one fails.
                        for idx, img in enumerate(original_crops):
                            part = await read_one(
                                original_crop=img, cleaned_crop=cleaned_crops[idx],
                                page_idx=page_idx, system_idx=idx + 1,
                                page_warnings=page_warnings, total_systems=len(original_crops),
                                client=client,
                            )
                            if sum(len(c["notes"]) for c in chunks) + len(part["notes"]) > MAX_NOTES:
                                raise HTTPException(413, "Too many notes; use smaller batches")
                            chunks.append(part)
                            if on_progress is not None:
                                on_progress(snapshot(True))
                        summaries.append({
                            "page": page_idx + 1,
                            "systems": len(original_crops),
                            "orientation_degrees_ccw": prepared.orientation_degrees,
                            "rotation_confidence": prepared.rotation_confidence,
                            "warnings": page_warnings,
                            "annotation_fraction": round(prepared.masks.get("annotation_fraction", 0), 6),
                        })
                        # Release page and crop images before decoding the next page.
                        del original_crops, cleaned_crops, prepared, img
                        fitz.TOOLS.store_shrink(100)
        except TimeoutError:
            if chunks:
                return snapshot(True, "omr_time_budget_exceeded")
            raise HTTPException(504, detail="omr_time_budget_exceeded") from None
        except HTTPException as exc:
            if chunks:
                reason = exc.detail.get("code", "omr_stopped") if isinstance(exc.detail, dict) else str(exc.detail)
                return snapshot(True, reason[:160])
            raise
        except Exception as exc:
            if chunks:
                return snapshot(True, "omr_system_failed_" + type(exc).__name__)
            raise
        return snapshot(False)
    finally:
        doc.close()
