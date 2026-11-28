"""
MMVoiceNote — Production Python FastAPI Backend
Created by AI GURU Tech.

=====================================================================
QUICK SETUP & DEPLOYMENT (Render.com / Railway.app / Local)
=====================================================================
1. Install dependencies (requirements.txt):
   fastapi==0.115.6
   uvicorn[standard]==0.32.1
   httpx==0.28.1
   python-multipart==0.0.19
   python-dotenv==1.0.1
   pydantic==2.10.3

2. Set Environment Variables:
   GEMINI_API_KEY=your_google_ai_studio_api_key
   ALLOWED_ORIGINS=https://your-frontend-domain.netlify.app
   RATE_LIMIT_PER_MIN=30

3. Run Locally:
   uvicorn main:app --reload --port 8000

4. Render / Railway Start Command:
   uvicorn main:app --host 0.0.0.0 --port $PORT
=====================================================================
"""

import asyncio
import base64
import io
import json
import os
import re
import time
import wave
from collections import defaultdict
from typing import Dict, List, Literal

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

# Optional: Load local .env file during development
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ==================== CONFIGURATION ====================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-3-flash-preview").strip()
GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts").strip()
ALLOWED_ORIGINS_RAW = os.getenv("ALLOWED_ORIGINS", "*").strip()
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))
MAX_AUDIO_SIZE_BYTES = int(os.getenv("MAX_AUDIO_MB", "20")) * 1024 * 1024  # Default 20MB

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

# 6 Voice Profiles matching mmvoicenote.html Frontend
VOICE_PROFILES: Dict[str, Dict[str, str]] = {
    "child_female": {
        "voiceName": "Leda",
        "stylePrompt": "Speak in a bright, cheerful, high-pitched young girl child's voice",
    },
    "child_male": {
        "voiceName": "Puck",
        "stylePrompt": "Speak in an energetic, playful young boy child's voice",
    },
    "youth_female": {
        "voiceName": "Aoede",
        "stylePrompt": "Speak in a clear, natural, friendly young woman's voice",
    },
    "youth_male": {
        "voiceName": "Fenrir",
        "stylePrompt": "Speak in a lively, clear, friendly young man's voice",
    },
    "adult_female": {
        "voiceName": "Kore",
        "stylePrompt": "Speak in a calm, warm, mature adult woman's voice",
    },
    "adult_male": {
        "voiceName": "Charon",
        "stylePrompt": "Speak in a deep, steady, authoritative mature adult man's voice",
    },
}


# ==================== APP & CORS SETUP ====================
app = FastAPI(
    title="MMVoiceNote API",
    description="Bilingual (Myanmar & English) AI Voice Note Backend by AI GURU Tech.",
    version="1.0.0",
)

allowed_origins = (
    ["*"]
    if ALLOWED_ORIGINS_RAW == "*"
    else [origin.strip() for origin in ALLOWED_ORIGINS_RAW.split(",") if origin.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ==================== SIMPLE IN-MEMORY RATE LIMITER ====================
# Protects your Gemini API quota from public spam/abuse
_ip_request_log: Dict[str, List[float]] = defaultdict(list)


def check_rate_limit(request: Request) -> None:
    """Allow up to RATE_LIMIT_PER_MIN requests per minute per client IP."""
    forwarded_for = request.headers.get("x-forwarded-for")
    client_ip = (
        forwarded_for.split(",")[0].strip()
        if forwarded_for
        else (request.client.host if request.client else "unknown")
    )
    now = time.time()
    window_start = now - 60.0

    # Keep only timestamps within the last 60 seconds
    recent_calls = [ts for ts in _ip_request_log[client_ip] if ts > window_start]
    if len(recent_calls) >= RATE_LIMIT_PER_MIN:
        raise HTTPException(
            status_code=429,
            detail="တောင်းဆိုမှု များပြားနေပါသည်။ ခေတ္တစောင့်ပြီး ပြန်လည်ကြိုးစားပါ။ (Rate limit exceeded)",
        )
    recent_calls.append(now)
    _ip_request_log[client_ip] = recent_calls


def require_api_key() -> str:
    """Verify that GEMINI_API_KEY is configured on the server."""
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Server configuration error: GEMINI_API_KEY is not set.",
        )
    return GEMINI_API_KEY


# ==================== HELPER FUNCTIONS ====================
def clean_mime_type(raw_mime: str | None) -> str:
    """Strip codec parameters (e.g., 'audio/webm;codecs=opus' -> 'audio/webm')."""
    if not raw_mime:
        return "audio/webm"
    cleaned = raw_mime.split(";")[0].strip().lower()
    return cleaned if cleaned.startswith("audio/") else "audio/webm"


def pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
    """Wrap raw 16-bit mono PCM audio bytes into a standard WAV container."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)      # Mono
        wav_file.setsampwidth(2)      # 16-bit PCM (2 bytes per sample)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return buffer.getvalue()


async def call_gemini_with_retry(
    model: str, payload: dict, max_retries: int = 3
) -> dict:
    """Call Gemini REST API asynchronously with exponential backoff on transient errors."""
    api_key = require_api_key()
    url = f"{GEMINI_BASE_URL}/{model}:generateContent?key={api_key}"
    delay = 1.0

    async with httpx.AsyncClient(timeout=60.0) as client:
        for attempt in range(max_retries + 1):
            try:
                response = await client.post(
                    url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
                if response.status_code == 200:
                    return response.json()

                # Retry on rate limit or server-side errors
                if response.status_code in (429, 500, 502, 503, 504):
                    if attempt == max_retries:
                        raise HTTPException(
                            status_code=502,
                            detail=f"AI service temporarily unavailable (HTTP {response.status_code}).",
                        )
                    await asyncio.sleep(delay)
                    delay *= 2
                    continue

                # Non-retryable client error
                raise HTTPException(
                    status_code=400,
                    detail=f"AI API Error ({response.status_code}): {response.text[:200]}",
                )
            except httpx.RequestError as exc:
                if attempt == max_retries:
                    raise HTTPException(
                        status_code=504,
                        detail=f"Failed to reach AI service: {str(exc)}",
                    )
                await asyncio.sleep(delay)
                delay *= 2

    raise HTTPException(status_code=500, detail="Unexpected AI request failure.")


# ==================== PYDANTIC SCHEMAS ====================
class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Text to convert to speech")
    voiceProfile: str = Field(default="youth_female", description="Voice profile key")


class TransformRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=15000, description="Note text to transform")
    action: Literal["clean", "summarize"] = Field(default="clean")


# ==================== API ENDPOINTS ====================
@app.get("/")
async def root():
    """Basic API info endpoint."""
    return {
        "app": "MMVoiceNote Backend API",
        "creator": "AI GURU Tech.",
        "status": "running",
        "endpoints": ["/api/stt", "/api/tts", "/api/transform", "/health"],
    }


@app.get("/health")
async def health_check():
    """Health check endpoint for Render / Railway / Uptime monitors."""
    return {
        "status": "ok",
        "api_key_configured": bool(GEMINI_API_KEY),
        "timestamp": int(time.time()),
    }


@app.post("/api/stt")
async def speech_to_text(
    request: Request,
    file: UploadFile = File(...),
    language: str = Form("bilingual"),
):
    """
    Convert uploaded audio file (WebM, MP4/M4A, MP3, WAV, OGG) into
    Myanmar Unicode / English text with an auto-generated title.
    """
    check_rate_limit(request)

    try:
        audio_bytes = await file.read()
        if not audio_bytes or len(audio_bytes) < 200:
            raise HTTPException(status_code=400, detail="အသံဖိုင် အလွန်တိုနေပါသည် သို့မဟုတ် ဗလာဖြစ်နေပါသည်။")
        if len(audio_bytes) > MAX_AUDIO_SIZE_BYTES:
            raise HTTPException(status_code=413, detail="အသံဖိုင် အရွယ်အစား ကြီးလွန်းနေပါသည် (Max 20MB)။")

        mime_type = clean_mime_type(file.content_type)
        base64_audio = base64.b64encode(audio_bytes).decode("utf-8")

        lang_prompt_map = {
            "my": "Transcribe this audio accurately into Myanmar Unicode (မြန်မာဘာသာ) only.",
            "en": "Transcribe this audio accurately into English only.",
            "bilingual": "Transcribe this audio accurately in Myanmar Unicode and English (Bilingual / Burlinglish) exactly as spoken.",
        }
        instruction = lang_prompt_map.get(language, lang_prompt_map["bilingual"])
        prompt = (
            f"{instruction} Fix minor punctuation for readability. "
            "Also create a short 3-6 word title in the same language. "
            'Return strictly valid JSON with keys "title" and "text". '
            'If the audio has no clear speech, return {"title": "", "text": ""}.'
        )

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": mime_type, "data": base64_audio}},
                    ],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {
                        "title": {"type": "STRING"},
                        "text": {"type": "STRING"},
                    },
                    "required": ["title", "text"],
                },
            },
        }

        result = await call_gemini_with_retry(GEMINI_TEXT_MODEL, payload)
        parts = result.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        raw_text = next((p.get("text", "") for p in parts if p.get("text")), "")

        try:
            cleaned_json = re.sub(r"^```json\s*|```$", "", raw_text.strip(), flags=re.IGNORECASE)
            parsed = json.loads(cleaned_json)
            return {
                "title": str(parsed.get("title", "")).strip(),
                "text": str(parsed.get("text", "")).strip(),
            }
        except json.JSONDecodeError:
            return {"title": "", "text": raw_text.strip()}

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT processing error: {str(exc)}")


@app.post("/api/tts")
async def text_to_speech(request: Request, body: TTSRequest):
    """
    Convert Myanmar or English text into natural speech (.WAV audio)
    using one of the 6 gender/age voice profiles.
    """
    check_rate_limit(request)

    try:
        profile = VOICE_PROFILES.get(body.voiceProfile, VOICE_PROFILES["youth_female"])
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": (
                                f"{profile['stylePrompt']}. Read the following text clearly and "
                                "naturally in its original language without adding any extra words:\n\n"
                                f"{body.text.strip()}"
                            )
                        }
                    ]
                }
            ],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {"voiceName": profile["voiceName"]}
                    }
                },
            },
            "model": GEMINI_TTS_MODEL,
        }

        result = await call_gemini_with_retry(GEMINI_TTS_MODEL, payload)
        parts = result.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        audio_part = next(
            (p for p in parts if p.get("inlineData") and p["inlineData"].get("data")),
            None,
        )

        if not audio_part:
            raise HTTPException(
                status_code=502,
                detail="AI မှ အသံဒေတာ ပြန်မပို့ပါ။ စာသားအနည်းငယ် ပြင်၍ ပြန်စမ်းကြည့်ပါ။",
            )

        inline_data = audio_part["inlineData"]
        mime_type = inline_data.get("mimeType", "audio/L16;rate=24000")
        rate_match = re.search(r"rate=(\d+)", mime_type)
        sample_rate = int(rate_match.group(1)) if rate_match else 24000

        pcm_bytes = base64.b64decode(inline_data["data"])
        wav_bytes = pcm_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": f'inline; filename="mmvoicenote_{body.voiceProfile}.wav"',
                "Cache-Control": "public, max-age=3600",
            },
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS processing error: {str(exc)}")


@app.post("/api/transform")
async def transform_text(request: Request, body: TransformRequest):
    """Clean up grammar/punctuation or summarize note text into bullet points."""
    check_rate_limit(request)

    try:
        if body.action == "clean":
            prompt = (
                "Clean up grammar, spelling, and punctuation of the following text while keeping "
                "the exact same language(s) (Myanmar Unicode / English) and meaning. "
                f"Return ONLY the cleaned text:\n\n{body.text.strip()}"
            )
        else:
            prompt = (
                "Summarize the following text into clear, concise bullet points using the same "
                f"language(s) (Myanmar Unicode / English). Return ONLY the summary:\n\n{body.text.strip()}"
            )

        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        result = await call_gemini_with_retry(GEMINI_TEXT_MODEL, payload)
        parts = result.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        transformed_text = next((p.get("text", "") for p in parts if p.get("text")), "").strip()

        return {"text": transformed_text}

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Text transform error: {str(exc)}")