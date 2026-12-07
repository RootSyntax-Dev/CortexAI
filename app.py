"""
app.py — CortexAI Hybrid Agentic Flask Backend.

Connects DocumentRAGEngine and TabularMLEngine (from ml_engine.py) to low-latency
REST endpoints for document/CSV ingestion, session-scoped knowledge base management,
and multi-mode agentic chat (Gemini / Groq REST APIs with local NLP fallback).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from ml_engine import (
    DocumentRAGEngine,
    TabularMLEngine,
    answer_general_offline,
    generate_offline_code_snippet,
    get_ist_datetime_str,
    safe_eval_math,
)

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cortexai")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
IMAGE_EXTENSIONS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
ALLOWED_IMAGE_MIME_TYPES = set(IMAGE_EXTENSIONS.values())
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", *IMAGE_EXTENSIONS.keys()}
MAX_SESSIONS = 100
MAX_HISTORY_TURNS = 10

VALID_MODES = {
    "general assistant": "General Assistant",
    "general": "General Assistant",
    "document rag": "Document RAG",
    "rag": "Document RAG",
    "data analyst": "Data Analyst",
    "data": "Data Analyst",
    "code architect": "Code Architect",
    "code": "Code Architect",
}

_DIRECT_STYLE_RULE = (
    "Start directly with the answer—never open with robotic greetings, self-introductions "
    "(such as 'Greetings. I am CortexAI...'), or meta-preambles (such as 'Based on general knowledge...'). "
    "Answer casual greetings and single-fact questions (like 'hello' or 'what is today's date') in natural, "
    "concise sentences; only use bullet points when listing multiple items, steps, or data insights. "
)

MODE_SYSTEM_PROMPTS = {
    "General Assistant": (
        _DIRECT_STYLE_RULE
        + "Keep answers crisp, natural, and direct without unnecessary filler. "
        "Use provided document citations or dataset insights only when relevant."
    ),
    "Document RAG": (
        _DIRECT_STYLE_RULE
        + "Answer strictly from the retrieved document passages without filler, using bullet points only for multiple findings. "
        "Cite sources inline with their exact [filename (Page X)] tags. If the retrieved context lacks the answer, state that directly."
    ),
    "Data Analyst": (
        _DIRECT_STYLE_RULE
        + "Interpret the uploaded tabular dataset statistics, missing values, feature correlations, and chart summaries "
        "with concrete quantitative insights, using short bullet points for multi-metric breakdowns."
    ),
    "Code Architect": (
        _DIRECT_STYLE_RULE
        + "Match code complexity strictly to the user's request. For simple coding questions (basic arithmetic, loops, "
        "functions, or algorithms), provide clean, minimal, idiomatic code with brief inline comments and 1–2 lines of explanation—"
        "never over-engineer simple tasks with abstract base classes or design patterns unless the user explicitly asks for system architecture."
    ),
}


class SessionKnowledgeBase:
    """Thread-safe container holding RAG, tabular, DataFrame, and image state for one session."""

    def __init__(self) -> None:
        self.rag = DocumentRAGEngine()
        self.tabular = TabularMLEngine()
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.datasets: Dict[str, Dict[str, Any]] = {}
        self.dataframes: Dict[str, Any] = {}
        self.images: Dict[str, Dict[str, Any]] = {}
        self.last_accessed: float = time.time()

    def touch(self) -> None:
        self.last_accessed = time.time()


class SessionStore:
    """In-memory session store with bounded capacity for Render memory safety."""

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self._lock = threading.RLock()
        self._sessions: Dict[str, SessionKnowledgeBase] = {}
        self._max_sessions = max_sessions

    def get(self, session_id: str) -> SessionKnowledgeBase:
        with self._lock:
            kb = self._sessions.get(session_id)
            if kb is None:
                if len(self._sessions) >= self._max_sessions:
                    oldest_id = min(
                        self._sessions,
                        key=lambda sid: self._sessions[sid].last_accessed,
                    )
                    del self._sessions[oldest_id]
                kb = SessionKnowledgeBase()
                self._sessions[session_id] = kb
            kb.touch()
            return kb


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.secret_key = (
    os.getenv("FLASK_SECRET_KEY")
    or os.getenv("SECRET_KEY")
    or "cortexai-session-secret-key"
)

session_store = SessionStore()
store_lock = threading.RLock()


def _get_session_id() -> str:
    """Resolve a stable session identifier from header or Flask cookie session."""
    header_sid = request.headers.get("X-Session-ID", "").strip()
    if header_sid:
        return header_sid
    sid = session.get("kb_id")
    if not sid:
        sid = uuid.uuid4().hex
        session["kb_id"] = sid
    return sid


def _get_kb() -> SessionKnowledgeBase:
    return session_store.get(_get_session_id())


def _normalize_mode(raw_mode: Optional[str]) -> str:
    if not raw_mode:
        return "General Assistant"
    cleaned = raw_mode.strip().lower()
    return VALID_MODES.get(cleaned, "General Assistant")


def _normalize_api_key(raw_val: Any) -> Optional[str]:
    """Normalize an API key by stripping surrounding whitespace and accidental quotes."""
    val = str(raw_val or "").strip().strip('"').strip("'").strip()
    if not val:
        return None
    lower = val.lower()
    if lower.startswith("your_") or lower.endswith("_here") or "placeholder" in lower:
        return None
    return val


def _clean_env_key(env_name: str) -> Optional[str]:
    """Read an API key from env, ignoring blank or template placeholder values."""
    return _normalize_api_key(os.getenv(env_name))


def _infer_provider(clean_key: Optional[str], raw_provider: Optional[str]) -> Optional[str]:
    clean_provider = (raw_provider or "").strip().lower() or None
    if clean_provider in ("gemini", "google"):
        return "gemini"
    if clean_provider == "groq":
        return "groq"
    if clean_key:
        if clean_key.startswith("gsk_"):
            return "groq"
        return "gemini"
    return None


def _resolve_llm_credentials(
    payload_key: Optional[str],
    payload_provider: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve (provider, api_key) from request payload first, then environment."""
    clean_key = _normalize_api_key(payload_key)
    inferred_prov = _infer_provider(clean_key, payload_provider)

    env_gemini = _clean_env_key("GEMINI_API_KEY")
    env_groq = _clean_env_key("GROQ_API_KEY")

    if inferred_prov == "gemini":
        return "gemini", clean_key or env_gemini
    if inferred_prov == "groq":
        return "groq", clean_key or env_groq

    if env_gemini:
        return "gemini", env_gemini
    if env_groq:
        return "groq", env_groq

    return None, None


def _resolve_credential_chain(payload: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Resolve ordered credentials: primary_api_key -> backup_api_key -> api_key -> GEMINI_API_KEY -> GROQ_API_KEY."""
    chain: List[Tuple[str, str]] = []
    sources: List[str] = []
    seen_keys: set[str] = set()

    def _add(prov: Optional[str], key: Optional[str], source_label: str) -> None:
        if prov and key and key not in seen_keys:
            seen_keys.add(key)
            chain.append((prov, key))
            sources.append(f"{source_label}:{prov}")

    p_key = _normalize_api_key(payload.get("primary_api_key"))
    p_prov_raw = payload.get("primary_provider")
    if p_key:
        _add(_infer_provider(p_key, p_prov_raw), p_key, "primary_api_key")

    b_key = _normalize_api_key(payload.get("backup_api_key"))
    b_prov_raw = payload.get("backup_provider")
    if b_key:
        _add(_infer_provider(b_key, b_prov_raw), b_key, "backup_api_key")

    legacy_key = _normalize_api_key(payload.get("api_key"))
    legacy_prov_raw = payload.get("provider")
    if legacy_key:
        _add(_infer_provider(legacy_key, legacy_prov_raw), legacy_key, "api_key")

    if not chain:
        explicit_prov = _infer_provider(None, p_prov_raw or legacy_prov_raw)
        env_gemini = _clean_env_key("GEMINI_API_KEY")
        env_groq = _clean_env_key("GROQ_API_KEY")
        if explicit_prov == "groq":
            _add("groq", env_groq, "env:GROQ_API_KEY")
        elif explicit_prov == "gemini":
            _add("gemini", env_gemini, "env:GEMINI_API_KEY")
        else:
            _add("gemini", env_gemini, "env:GEMINI_API_KEY")
            _add("groq", env_groq, "env:GROQ_API_KEY")

    logger.info("Resolved credential chain (%d): %s", len(chain), sources or ["local-nlp"])
    return chain


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_STRONG_HINGLISH_RE = re.compile(
    r"\b(batao|bataye|samjhao|samjho|namaste|dhanyavaad|shukriya|taarikh|tarikh|"
    r"mausam|kaise|kya|nahi|nhi|haan|chahiye|kaun|kaha|kahan|kyun|kyu|kitna|kitni)\b",
    re.IGNORECASE,
)
_HINGLISH_SUPPORT_RE = re.compile(
    r"\b(hai|hain|hoon|hu|mera|meri|mere|aap|tum|bhai|yaar|acha|accha|theek|thik|aaj|kal|din|samay)\b",
    re.IGNORECASE,
)


def _detect_language(message: str) -> Tuple[str, str]:
    """Detect user message language/script: returns (detected_lang, prompt_label)."""
    text = (message or "").strip()
    if not text:
        return "en-IN", "English"
    if _DEVANAGARI_RE.search(text):
        return "hi-IN", "Hindi (Devanagari script)"
    strong_hits = len(_STRONG_HINGLISH_RE.findall(text))
    support_hits = len(_HINGLISH_SUPPORT_RE.findall(text))
    if strong_hits >= 1 and (strong_hits + support_hits >= 2 or strong_hits >= 1 and len(text.split()) <= 8):
        # Verify it's not an isolated English false positive (all tokens in _STRONG_HINGLISH_RE are Hindi)
        return "hi-IN", "Hinglish (Hindi written in Roman/Latin script)"
    if support_hits >= 2:
        return "hi-IN", "Hinglish (Hindi written in Roman/Latin script)"
    return "en-IN", "English"


def _parse_image_payload(raw_image: Any) -> Optional[Dict[str, str]]:
    """Validate and normalize an inline image payload ({mime_type, data_base64, filename})."""
    if not isinstance(raw_image, dict):
        return None
    raw_b64 = str(raw_image.get("data_base64") or "").strip()
    if not raw_b64:
        return None

    mime_type = str(raw_image.get("mime_type") or "").strip().lower()
    if raw_b64.startswith("data:") and ";base64," in raw_b64:
        header, raw_b64 = raw_b64.split(";base64,", 1)
        if not mime_type:
            mime_type = header.removeprefix("data:").strip().lower()

    if mime_type == "image/jpg":
        mime_type = "image/jpeg"
    if mime_type not in ALLOWED_IMAGE_MIME_TYPES:
        raise ValueError("Unsupported image mime_type. Allowed: image/png, image/jpeg, image/webp.")

    try:
        decoded = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image payload.") from exc

    if not decoded:
        raise ValueError("Image payload is empty.")
    if len(decoded) > MAX_UPLOAD_BYTES:
        raise ValueError("Image exceeds the 10 MB size limit.")

    filename = secure_filename(str(raw_image.get("filename") or "uploaded_image")) or "uploaded_image"
    return {
        "filename": filename,
        "mime_type": mime_type,
        "data_base64": base64.b64encode(decoded).decode("ascii"),
    }


def _build_csv_rag_text(analysis: Dict[str, Any]) -> str:
    """Create a compact text digest of a CSV profile so RAG queries can reference it."""
    parts = [analysis.get("summary_text", "")]
    for col_name, stats in analysis.get("numeric_summary", {}).items():
        parts.append(
            f"Column {col_name}: mean={stats.get('mean')}, min={stats.get('min')}, "
            f"max={stats.get('max')}, std={stats.get('std')}."
        )
    for corr in analysis.get("correlations", []):
        parts.append(
            f"Correlation between {corr['feature_1']} and {corr['feature_2']}: "
            f"r={corr['correlation']} ({corr['strength']} {corr['direction']})."
        )
    return "\n".join(p for p in parts if p)


def _format_dataset_insights(datasets: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    insights: List[Dict[str, Any]] = []
    for ds in datasets.values():
        insights.append(
            {
                "filename": ds["filename"],
                "row_count": ds["row_count"],
                "column_count": ds["column_count"],
                "missing_total": ds["missing_stats"]["total_missing"],
                "missing_percentage": ds["missing_stats"]["missing_percentage"],
                "columns_with_missing": ds["missing_stats"].get("columns_with_missing", {}),
                "numeric_summary": ds["numeric_summary"],
                "categorical_summary": ds.get("categorical_summary", {}),
                "correlations": ds["correlations"],
                "summary_text": ds["summary_text"],
            }
        )
    return insights


WMO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

_WEATHER_STOP_WORDS = {
    "today", "now", "currently", "right", "please", "weather", "temperature",
    "forecast", "climate", "humidity", "wind", "mausam", "rain", "raining",
    "what", "whats", "how", "hows", "is", "the", "a", "an", "in", "at", "for",
    "of", "tell", "me", "check", "my", "kaisa", "kaisi", "kaise", "hai", "hain",
    "aaj", "kal", "ka", "ki", "ke", "mein", "me", "mai", "batao", "bataye",
    "kya", "abhi", "current", "live", "outside", "here", "there",
}
_WEATHER_TRIGGER_RE = re.compile(
    r"\b(weather|temperature|forecast|mausam|rain|raining|humidity|climate|wind)\b",
    re.IGNORECASE,
)


def _is_weather_query(message: str, mode: str) -> bool:
    """Return True when the message asks about live weather/temperature outside coding mode."""
    if mode in ("Code Architect", "Data Analyst", "Document RAG"):
        return False
    lower = (message or "").strip().lower()
    if not _WEATHER_TRIGGER_RE.search(lower):
        return False
    if re.search(r"\b(code|python|flask|script|function|api|program|build|write)\b", lower):
        return False
    return True


def _extract_weather_city(message: str, mode: str) -> Optional[str]:
    """Extract a target city from English or Hindi/Hinglish weather queries."""
    if not _is_weather_query(message, mode):
        return None
    msg = (message or "").strip()

    patterns = [
        r"(?:weather|temperature|forecast|mausam|climate|humidity|rain)\s+(?:in|for|at|of)\s+([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ\s.'-]{1,50})",
        r"([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ\s.'-]{1,50}?)\s+(?:ka|ki|ke)\s+(?:mausam|weather|temperature|climate|forecast)\b",
        r"([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ\s.'-]{1,50}?)\s+(?:mein|me|mai)\b",
        r"\b(?:in|of|for|at)\s+([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ\s.'-]{1,50})",
        r"([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ\s.'-]{1,50}?)\s+(?:weather|temperature|forecast|mausam|climate)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, msg, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1).strip(" ?.,!\"'")
        tokens = [
            t for t in candidate.split()
            if t.lower().strip(".,?!") not in _WEATHER_STOP_WORDS
        ]
        cleaned_city = " ".join(tokens).strip(" ?.,!\"'")
        if len(cleaned_city) >= 2:
            return cleaned_city
    return None


def _detect_user_city() -> str:
    """Auto-detect the user's city via http://ip-api.com/json/, defaulting to 'Bengaluru'."""
    try:
        resp = requests.get("http://ip-api.com/json/", timeout=(3, 3))
        resp.raise_for_status()
        city = str(resp.json().get("city") or "").strip()
        if city:
            return city
    except Exception as exc:
        logger.warning("IP geolocation lookup failed, defaulting to Bengaluru: %s", exc)
    return "Bengaluru"


def _fetch_live_weather(city: str) -> Optional[Dict[str, Any]]:
    """Fetch current weather from Open-Meteo geocoding + forecast APIs (no key required)."""
    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=(4, 4),
        )
        geo_resp.raise_for_status()
        results = geo_resp.json().get("results") or []
        if not results:
            return None

        place = results[0]
        lat = place["latitude"]
        lon = place["longitude"]
        name_parts = [place.get("name"), place.get("admin1"), place.get("country")]
        location_label = ", ".join(str(p) for p in name_parts if p)

        wx_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
            timeout=(4, 4),
        )
        wx_resp.raise_for_status()
        current = wx_resp.json().get("current") or {}
        if not current:
            return None

        temp_c = current.get("temperature_2m")
        feels_c = current.get("apparent_temperature")
        humidity = current.get("relative_humidity_2m")
        wind_kmh = current.get("wind_speed_10m")
        wmo_code = current.get("weather_code")
        condition = WMO_WEATHER_CODES.get(wmo_code, "Unknown conditions")

        summary = (
            f"LIVE WEATHER DATA for {location_label}: {condition}, "
            f"Temperature {temp_c}°C (feels like {feels_c}°C), "
            f"Humidity {humidity}%, Wind {wind_kmh} km/h."
        )
        return {
            "location": location_label,
            "temperature_c": temp_c,
            "feels_like_c": feels_c,
            "humidity_pct": humidity,
            "wind_kmh": wind_kmh,
            "condition": condition,
            "summary": summary,
        }
    except Exception as exc:
        logger.warning("Open-Meteo weather lookup failed for '%s': %s", city, exc)
        return None


def _build_context_block(
    mode: str,
    citations: List[Dict[str, Any]],
    data_insights: List[Dict[str, Any]],
    weather_info: Optional[Dict[str, Any]] = None,
    csv_query_contexts: Optional[List[str]] = None,
) -> str:
    sections: List[str] = []

    if weather_info:
        sections.append(f"Live Weather Data:\n{weather_info['summary']}")

    if mode == "Document RAG" and citations:
        rag_lines = [
            f"[{idx}] {item['citation']} (Confidence: {item['confidence']}%)\n{item['passage']}"
            for idx, item in enumerate(citations, start=1)
        ]
        sections.append("Retrieved Document Passages:\n" + "\n\n".join(rag_lines))

    if mode == "Data Analyst" and data_insights:
        ds_lines: List[str] = []
        for ds in data_insights:
            ds_lines.append(
                f"Dataset: {ds['filename']} ({ds['row_count']} rows x {ds['column_count']} columns, "
                f"missing={ds['missing_total']} / {ds['missing_percentage']}%)"
            )
            if ds.get("columns_with_missing"):
                miss_str = "; ".join(
                    f"{col}: {info['count']} ({info['percentage']}%)"
                    for col, info in ds["columns_with_missing"].items()
                )
                ds_lines.append(f"Missing Values by Column: {miss_str}")
            if ds["numeric_summary"]:
                stats_str = "; ".join(
                    f"{col} (mean={s['mean']}, median={s['median']}, std={s['std']}, min={s['min']}, max={s['max']})"
                    for col, s in ds["numeric_summary"].items()
                )
                ds_lines.append(f"Numeric Statistics: {stats_str}")
            if ds.get("categorical_summary"):
                cat_parts = []
                for col, items in list(ds["categorical_summary"].items())[:4]:
                    vals = ", ".join(f"{it['value']} ({it['count']})" for it in items[:3])
                    cat_parts.append(f"{col}: [{vals}]")
                if cat_parts:
                    ds_lines.append(f"Top Categories: {'; '.join(cat_parts)}")
            if ds["correlations"]:
                corr_str = "; ".join(
                    f"{c['feature_1']} & {c['feature_2']} (r={c['correlation']}, {c['strength']} {c['direction']})"
                    for c in ds["correlations"]
                )
                ds_lines.append(f"Pearson Correlations: {corr_str}")
        if csv_query_contexts:
            ds_lines.extend(csv_query_contexts)
        sections.append("Statistical Dataset Brief:\n" + "\n".join(ds_lines))

    return "\n\n---\n\n".join(sections)


DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]
EXCLUDED_GEMINI_MODEL_SUBSTRINGS = (
    "tts",
    "embedding",
    "imagen",
    "image",
    "nano-banana",
    "customtools",
    "aqa",
    "audio",
    "vision-only",
)
GEMINI_REQUEST_TIMEOUT = (10, 15)  # (connect, read) seconds >= 15s for Render cold starts
GEMINI_RETRYABLE_STATUS_CODES = {400, 404, 429, 500, 503}
GEMINI_SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
]
WORKING_MODEL_TTL_SECONDS = 600  # 10 minutes
WORKING_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}
_model_cache_lock = threading.RLock()


def _cache_key_for_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def _get_cached_working_model(api_key: str) -> Optional[str]:
    key = _cache_key_for_api_key(api_key)
    with _model_cache_lock:
        entry = WORKING_MODEL_CACHE.get(key)
        if not entry:
            return None
        if time.time() >= float(entry.get("expires_at", 0.0)):
            WORKING_MODEL_CACHE.pop(key, None)
            return None
        return entry.get("model")


def _set_cached_working_model(api_key: str, model: str) -> None:
    key = _cache_key_for_api_key(api_key)
    with _model_cache_lock:
        WORKING_MODEL_CACHE[key] = {
            "model": model,
            "expires_at": time.time() + WORKING_MODEL_TTL_SECONDS,
        }


DEFAULT_GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
EXCLUDED_GROQ_MODEL_SUBSTRINGS = (
    "whisper",
    "orpheus",
    "prompt-guard",
    "safeguard",
    "guard",
    "tts",
    "embed",
)
WORKING_GROQ_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_cached_groq_model(api_key: str) -> Optional[str]:
    key = f"groq:{_cache_key_for_api_key(api_key)}"
    with _model_cache_lock:
        entry = WORKING_GROQ_MODEL_CACHE.get(key)
        if not entry:
            return None
        if time.time() >= float(entry.get("expires_at", 0.0)):
            WORKING_GROQ_MODEL_CACHE.pop(key, None)
            return None
        return entry.get("model")


def _set_cached_groq_model(api_key: str, model: str) -> None:
    key = f"groq:{_cache_key_for_api_key(api_key)}"
    with _model_cache_lock:
        WORKING_GROQ_MODEL_CACHE[key] = {
            "model": model,
            "expires_at": time.time() + WORKING_MODEL_TTL_SECONDS,
        }


def _evict_cached_groq_model(api_key: str, model: str) -> None:
    key = f"groq:{_cache_key_for_api_key(api_key)}"
    with _model_cache_lock:
        entry = WORKING_GROQ_MODEL_CACHE.get(key)
        if entry and entry.get("model") == model:
            WORKING_GROQ_MODEL_CACHE.pop(key, None)


def _evict_cached_working_model(api_key: str, model: str) -> None:
    key = _cache_key_for_api_key(api_key)
    with _model_cache_lock:
        entry = WORKING_MODEL_CACHE.get(key)
        if entry and entry.get("model") == model:
            WORKING_MODEL_CACHE.pop(key, None)


def _parse_gemini_text(data: Dict[str, Any]) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini API returned no candidates.")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise ValueError("Gemini API returned an empty response.")
    return text


def _redact_api_keys(text: str) -> str:
    """Strip any API key query parameters or URLs from strings before logging or returning."""
    cleaned = re.sub(r"([?&]key=)[^&\s\"']+", r"\1[REDACTED]", text or "")
    cleaned = re.sub(r"https?://\S+", "[external-endpoint]", cleaned)
    return cleaned


def _extract_gemini_error(resp: requests.Response) -> str:
    """Extract a clean short error reason from a Gemini HTTP error response without leaking URLs/keys."""
    err_msg = ""
    err_reason = ""
    try:
        err_obj = resp.json().get("error") or {}
        if isinstance(err_obj, dict):
            err_msg = str(err_obj.get("message", "") or "").strip()
            details = err_obj.get("details") or []
            if isinstance(details, list) and details and isinstance(details[0], dict):
                err_reason = str(details[0].get("reason", "") or "").strip()
            if not err_reason:
                err_reason = str(err_obj.get("status", "") or "").strip()
    except Exception:
        err_msg = ""

    if resp.status_code == 429 and not err_reason:
        err_reason = "Quota Exceeded"
    elif resp.status_code == 404 and not err_reason:
        err_reason = "Model Not Found"

    if not err_msg:
        err_msg = str(getattr(resp, "reason", "") or "Request failed").strip()
    else:
        first_line = err_msg.splitlines()[0].strip()
        if len(first_line) > 160:
            first_line = first_line[:157].rstrip() + "..."
        err_msg = first_line or err_msg

    if err_reason and err_reason not in err_msg:
        formatted = f"{resp.status_code} {err_reason}: {err_msg}"
    else:
        formatted = f"{resp.status_code}: {err_msg}"
    return _redact_api_keys(formatted)


def _extract_groq_error(resp: requests.Response) -> str:
    """Extract a clean short error reason from a Groq HTTP error response."""
    err_msg = ""
    err_code = ""
    try:
        err_obj = resp.json().get("error") or {}
        if isinstance(err_obj, dict):
            err_msg = str(err_obj.get("message", "") or "").strip()
            err_code = str(err_obj.get("code", "") or err_obj.get("type", "") or "").strip()
    except Exception:
        err_msg = ""

    if resp.status_code == 429 and not err_code:
        err_code = "Quota Exceeded"
    if not err_msg:
        err_msg = str(getattr(resp, "reason", "") or "Request failed").strip()

    formatted = f"{resp.status_code} {err_code}: {err_msg}" if err_code else f"{resp.status_code}: {err_msg}"
    return _redact_api_keys(formatted)


def _build_gemini_contents(
    system_prompt: str,
    user_prompt: str,
    history: List[Dict[str, Any]],
    image_data: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Build a valid alternating user/model contents array for the last 8 turns.

    System instructions are injected into the latest user turn to remain compatible
    with models that reject top-level systemInstruction fields. Optional image_data
    is attached as inline_data on the final user turn.
    """
    normalized_turns: List[Dict[str, str]] = []
    for turn in history[-8:]:
        role = "model" if turn.get("role") in ("assistant", "model") else "user"
        text = str(turn.get("content", "")).strip()
        if not text:
            continue
        if normalized_turns and normalized_turns[-1]["role"] == role:
            normalized_turns[-1]["text"] += f"\n\n{text}"
        else:
            normalized_turns.append({"role": role, "text": text})

    while normalized_turns and normalized_turns[0]["role"] == "model":
        normalized_turns.pop(0)

    final_user_text = f"Instructions:\n{system_prompt.strip()}\n\n{user_prompt.strip()}"
    if normalized_turns and normalized_turns[-1]["role"] == "user":
        normalized_turns[-1]["text"] += f"\n\n{final_user_text}"
    else:
        normalized_turns.append({"role": "user", "text": final_user_text})

    contents: List[Dict[str, Any]] = []
    last_idx = len(normalized_turns) - 1
    for idx, item in enumerate(normalized_turns):
        parts: List[Dict[str, Any]] = [{"text": item["text"]}]
        if idx == last_idx and image_data is not None:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": image_data["mime_type"],
                        "data": image_data["data_base64"],
                    }
                }
            )
        contents.append({"role": item["role"], "parts": parts})
    return contents


def _discover_gemini_models(api_key: str, exclude: set[str]) -> List[str]:
    """Query Google's models endpoint and return eligible text-chat models supporting generateContent."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return []
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={clean_key}"
    try:
        resp = requests.get(url, timeout=GEMINI_REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise RuntimeError(_redact_api_keys(str(exc))) from exc

    if resp.status_code >= 400:
        err_detail = _extract_gemini_error(resp)
        logger.warning("Gemini model discovery failed (%s).", err_detail)
        raise RuntimeError(err_detail)

    models = resp.json().get("models") or []

    discovered: List[str] = []
    for entry in models:
        methods = entry.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        raw_name = str(entry.get("name") or "")
        model_id = raw_name.removeprefix("models/").strip()
        lower_id = model_id.lower()
        if not model_id or model_id in exclude:
            continue
        if any(bad in lower_id for bad in EXCLUDED_GEMINI_MODEL_SUBSTRINGS):
            continue
        discovered.append(model_id)

    def _model_priority(mid: str) -> Tuple[int, str]:
        ml = mid.lower()
        if ml.startswith("gemini-3.") and "flash" in ml and "preview" not in ml:
            return (0, ml)
        if ml.startswith("gemini-") and "flash" in ml and "preview" not in ml:
            return (1, ml)
        if ml.startswith("gemini-") and "flash" in ml:
            return (2, ml)
        if ml.startswith("gemini-"):
            return (3, ml)
        return (4, ml)

    discovered.sort(key=_model_priority)
    return discovered[:4]


def _get_gemini_generate_url(model: str) -> str:
    """Return the Google Generative Language API generateContent endpoint for a model."""
    return f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _call_gemini_api(
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    history: List[Dict[str, Any]],
    image_data: Optional[Dict[str, str]] = None,
) -> Tuple[str, str]:
    api_key = (api_key or "").strip()
    if not api_key:
        raise ValueError("Gemini API key is empty.")

    cached_model = _get_cached_working_model(api_key)
    env_model = (os.getenv("GEMINI_MODEL") or "").strip()
    candidate_models: List[str] = []
    for name in (
        ([cached_model] if cached_model else [])
        + ([env_model] if env_model else [])
        + DEFAULT_GEMINI_MODELS
    ):
        if name and name not in candidate_models:
            candidate_models.append(name)

    contents = _build_gemini_contents(system_prompt, user_prompt, history, image_data=image_data)
    payload = {
        "contents": contents,
        "safetySettings": GEMINI_SAFETY_SETTINGS,
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 1024,
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    last_error_msg: Optional[str] = None
    last_exc: Optional[Exception] = None
    tried: set[str] = set()
    static_statuses: List[int] = []

    def _try_model(model: str) -> Optional[str]:
        nonlocal last_error_msg, last_exc
        url = _get_gemini_generate_url(model)
        try:
            resp = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=GEMINI_REQUEST_TIMEOUT,
            )
        except requests.exceptions.Timeout as exc:
            last_exc = exc
            _evict_cached_working_model(api_key, model)
            logger.warning(
                "Gemini model '%s' timed out after %ss; trying next model.",
                model,
                GEMINI_REQUEST_TIMEOUT,
            )
            return None
        except requests.RequestException as exc:
            _evict_cached_working_model(api_key, model)
            raise RuntimeError(_redact_api_keys(str(exc))) from exc

        if resp.status_code in GEMINI_RETRYABLE_STATUS_CODES:
            err_detail = _extract_gemini_error(resp)
            _evict_cached_working_model(api_key, model)
            if resp.status_code == 400 and (
                "API_KEY_INVALID" in err_detail
                or "API key not valid" in err_detail
                or "FAILED_PRECONDITION" in err_detail
                or "location is not supported" in err_detail.lower()
            ):
                logger.warning("Gemini API key/region rejected (%s).", err_detail)
                raise RuntimeError(err_detail)
            static_statuses.append(resp.status_code)
            last_error_msg = err_detail
            logger.warning(
                "Gemini model '%s' failed (%s); trying next model.",
                model,
                last_error_msg,
            )
            return None

        if resp.status_code >= 400:
            err_detail = _extract_gemini_error(resp)
            _evict_cached_working_model(api_key, model)
            logger.warning("Gemini model '%s' rejected request (%s).", model, err_detail)
            raise RuntimeError(err_detail)

        text = _parse_gemini_text(resp.json())
        _set_cached_working_model(api_key, model)
        return text

    for model in candidate_models:
        tried.add(model)
        result_text = _try_model(model)
        if result_text is not None:
            return result_text, model

    # If static model names failed with 400/404, dynamically discover eligible chat models.
    if 404 in static_statuses or 400 in static_statuses:
        discovered_models = _discover_gemini_models(api_key, exclude=tried)
        for discovered_model in discovered_models:
            logger.info("Trying discovered Gemini fallback model: %s", discovered_model)
            tried.add(discovered_model)
            result_text = _try_model(discovered_model)
            if result_text is not None:
                return result_text, discovered_model

    if last_error_msg is not None:
        raise RuntimeError(last_error_msg)
    if last_exc is not None:
        raise RuntimeError("Gemini request timed out.") from last_exc
    raise ValueError("No working Gemini model found.")


def _discover_groq_models(api_key: str, exclude: set[str]) -> List[str]:
    """Query Groq's /models endpoint and return eligible chat models when defaults fail."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return []
    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {clean_key}"},
            timeout=(10, 15),
        )
    except requests.RequestException as exc:
        raise RuntimeError(_redact_api_keys(str(exc))) from exc

    if resp.status_code >= 400:
        err_detail = _extract_groq_error(resp)
        logger.warning("Groq model discovery failed (%s).", err_detail)
        raise RuntimeError(err_detail)

    models = resp.json().get("data") or []
    discovered: List[str] = []
    for entry in models:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "").strip()
        lower_id = model_id.lower()
        if not model_id or model_id in exclude:
            continue
        if any(bad in lower_id for bad in EXCLUDED_GROQ_MODEL_SUBSTRINGS):
            continue
        discovered.append(model_id)

    def _groq_priority(mid: str) -> Tuple[int, str]:
        ml = mid.lower()
        if "qwen" in ml:
            return (0, ml)
        if "llama" in ml:
            return (1, ml)
        if "gpt-oss" in ml:
            return (2, ml)
        return (3, ml)

    discovered.sort(key=_groq_priority)
    return discovered[:4]


def _call_groq_api(
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    history: List[Dict[str, Any]],
    max_tokens: int = 1200,
    temperature: float = 0.4,
    return_model: bool = False,
) -> Any:
    api_key = (api_key or "").strip()
    if not api_key:
        raise ValueError("Groq API key is empty.")

    cached_model = _get_cached_groq_model(api_key)
    env_model = (os.getenv("GROQ_MODEL") or "").strip()
    candidate_models: List[str] = []
    for name in (
        ([cached_model] if cached_model else [])
        + ([env_model] if env_model else [])
        + DEFAULT_GROQ_MODELS
    ):
        if name and name not in candidate_models:
            candidate_models.append(name)

    url = "https://api.groq.com/openai/v1/chat/completions"
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for turn in history[-MAX_HISTORY_TURNS:]:
        role = "assistant" if turn.get("role") in ("assistant", "model") else "user"
        text = str(turn.get("content", "")).strip()
        if text:
            messages.append({"role": role, "content": text})

    messages.append({"role": "user", "content": user_prompt})
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_error_msg: Optional[str] = None
    last_exc: Optional[Exception] = None
    tried: set[str] = set()
    static_statuses: List[int] = []

    def _try_groq_model(model: str) -> Optional[str]:
        nonlocal last_error_msg, last_exc
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=(10, 20))
        except requests.exceptions.Timeout as exc:
            last_exc = exc
            _evict_cached_groq_model(api_key, model)
            logger.warning("Groq model '%s' timed out; trying next model.", model)
            return None
        except requests.RequestException as exc:
            _evict_cached_groq_model(api_key, model)
            raise RuntimeError(_redact_api_keys(str(exc))) from exc

        if resp.status_code in (400, 404, 429, 500, 503):
            err_detail = _extract_groq_error(resp)
            _evict_cached_groq_model(api_key, model)
            static_statuses.append(resp.status_code)
            last_error_msg = err_detail
            logger.warning("Groq model '%s' failed (%s); trying next model.", model, err_detail)
            return None

        if resp.status_code >= 400:
            err_detail = _extract_groq_error(resp)
            _evict_cached_groq_model(api_key, model)
            raise RuntimeError(err_detail)

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            last_error_msg = f"Groq model '{model}' returned no choices."
            return None
        msg_obj = choices[0].get("message") or {}
        text = str(msg_obj.get("content") or "").strip()
        if not text:
            last_error_msg = f"Groq model '{model}' returned empty content."
            return None
        _set_cached_groq_model(api_key, model)
        return text

    for model in candidate_models:
        tried.add(model)
        result_text = _try_groq_model(model)
        if result_text is not None:
            return (result_text, model) if return_model else result_text

    if 404 in static_statuses or 400 in static_statuses:
        discovered_models = _discover_groq_models(api_key, exclude=tried)
        for discovered_model in discovered_models:
            logger.info("Trying discovered Groq fallback model: %s", discovered_model)
            tried.add(discovered_model)
            result_text = _try_groq_model(discovered_model)
            if result_text is not None:
                return (result_text, discovered_model) if return_model else result_text

    if last_error_msg is not None:
        raise RuntimeError(last_error_msg)
    if last_exc is not None:
        raise RuntimeError("Groq request timed out") from last_exc
    raise ValueError("No working Groq model found.")


def _extract_top_sentences(query: str, citations: List[Dict[str, Any]], limit: int = 3) -> List[str]:
    """Select the highest-overlap sentences from retrieved passages for local synthesis."""
    query_tokens = set(re.findall(r"[a-z0-9]{2,}", query.lower()))
    scored: List[Tuple[float, str]] = []

    for item in citations:
        sentences = re.split(r"(?<=[.!?])\s+", item["passage"])
        base_conf = float(item["confidence"]) / 100.0
        for sent in sentences:
            cleaned = sent.strip()
            if len(cleaned) < 20:
                continue
            sent_tokens = set(re.findall(r"[a-z0-9]{2,}", cleaned.lower()))
            overlap = len(query_tokens & sent_tokens)
            score = overlap + base_conf
            scored.append((score, f"{cleaned} [{item['citation']}]"))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    seen = set()
    selected: List[str] = []
    for _, line in scored:
        if line not in seen:
            seen.add(line)
            selected.append(line)
        if len(selected) >= limit:
            break
    return selected


def _synthesize_data_insights(query: str, data_insights: List[Dict[str, Any]]) -> str:
    if not data_insights:
        return (
            "No CSV dataset is loaded in this session yet. Upload a `.csv` file to generate "
            "automated statistical profiling, correlation rankings, and Chart.js visualizations."
        )

    query_lower = query.lower()
    sections: List[str] = []

    for ds in data_insights:
        lines = [
            f"**Dataset `{ds['filename']}`**: {ds['row_count']} rows × {ds['column_count']} columns "
            f"| Missing cells: {ds['missing_total']} ({ds['missing_percentage']}%)"
        ]

        matched_cols = [
            col for col in ds["numeric_summary"] if col.lower() in query_lower
        ]
        target_cols = matched_cols or list(ds["numeric_summary"].keys())[:4]

        if target_cols:
            lines.append("**Key Numeric Metrics:**")
            for col in target_cols:
                s = ds["numeric_summary"][col]
                lines.append(
                    f"- `{col}`: mean = {s['mean']}, median = {s.get('median')}, "
                    f"min = {s['min']}, max = {s['max']}, std = {s['std']}"
                )

        if ds.get("categorical_summary"):
            lines.append("**Top Categories:**")
            for col, items in list(ds["categorical_summary"].items())[:3]:
                summary_vals = ", ".join(f"{it['value']} ({it['count']})" for it in items[:3])
                lines.append(f"- `{col}`: {summary_vals}")

        if ds["correlations"]:
            lines.append("**Strongest Feature Correlations:**")
            for corr in ds["correlations"][:3]:
                lines.append(
                    f"- `{corr['feature_1']}` ↔ `{corr['feature_2']}`: "
                    f"r = {corr['correlation']} ({corr['strength']} {corr['direction']})"
                )

        sections.append("\n".join(lines))

    return "\n\n".join(sections)


def _local_nlp_fallback(
    message: str,
    mode: str,
    citations: List[Dict[str, Any]],
    data_insights: List[Dict[str, Any]],
    kb: SessionKnowledgeBase,
    llm_error: Optional[str] = None,
    client_datetime: Optional[str] = None,
    weather_info: Optional[Dict[str, Any]] = None,
    image_data: Optional[Dict[str, str]] = None,
    detected_lang: str = "en-IN",
) -> str:
    """Fast local NLP extractive synthesis fallback when no external LLM API key is active."""
    header_note = ""

    def _with_weather(text: str) -> str:
        if weather_info and weather_info.get("summary"):
            summary = weather_info["summary"]
            if summary not in text:
                return f"{text}\n\n{summary}" if text else summary
        return text

    if mode == "Data Analyst":
        exact_answers: List[str] = []
        for doc_id, df in kb.dataframes.items():
            fname = kb.documents.get(doc_id, {}).get("filename", "dataset.csv")
            ans = kb.tabular.answer_query_offline(df, message, filename=fname)
            if ans:
                exact_answers.append(ans)
        if exact_answers:
            return _with_weather(header_note + "\n\n".join(exact_answers))
        body = _synthesize_data_insights(message, data_insights)
        return _with_weather(header_note + body)

    if mode == "Document RAG":
        if _CASUAL_GREETING_RE.fullmatch(message.strip()):
            return (
                "Namaste! Uploaded documents ke baare mein koi bhi sawal puch sakte hain."
                if detected_lang == "hi-IN"
                else "Hello! Ask me anything about your uploaded documents."
            )
        if not kb.documents and not kb.datasets:
            return (
                "No documents are indexed in your session yet. Upload a `.pdf`, `.txt`, `.md`, or `.csv` "
                "file to run TF-IDF semantic retrieval with page citations."
            )
        if not citations:
            matched_file_chunks = [
                c for c in kb.rag.chunks
                if c["filename"].lower() in message.lower()
                or Path(c["filename"]).stem.lower() in message.lower()
            ]
            if matched_file_chunks:
                return "\n".join(
                    f"- {c['text']} [{c['filename']} (Page {c['page']})]"
                    for c in matched_file_chunks[:3]
                )
            return (
                "No matching passages exceeded the similarity threshold across the "
                f"{len(kb.documents)} active file(s). Try using more specific terms from your uploaded files."
            )

        return kb.rag.synthesize_local_answer(message, citations, limit=4)

    if mode == "Code Architect":
        snippet = generate_offline_code_snippet(message)
        if snippet:
            return header_note + snippet

        q = message.lower()
        guidance: List[str] = []
        if any(k in q for k in ("rag", "tfidf", "search", "vector", "nlp")):
            guidance.append(
                "- **Pipeline Pattern**: Keep chunking deterministic (~450 chars, 80-char overlap), "
                "fit `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)`, and rank with `cosine_similarity` "
                "to maintain sub-10ms retrieval latency without GPU memory overhead."
            )
        elif any(k in q for k in ("flask", "api", "endpoint", "gunicorn", "render", "backend")):
            guidance.append(
                "- **Service Pattern**: Isolate per-session state behind a `threading.RLock`, enforce upload "
                "`MAX_CONTENT_LENGTH`, return structured JSON errors, and deploy with `gunicorn --workers 1 --threads 4 app:app` "
                "to keep in-memory session knowledge bases consistent on single-instance hosts."
            )
        elif any(k in q for k in ("pandas", "csv", "chart", "data", "ml")):
            guidance.append(
                "- **Analytics Pattern**: Sanitize `NaN`/`Inf` values before JSON serialization, downsample line series "
                "to <= 60 points for responsive rendering, and exclude monotonic ID columns when selecting trend features."
            )
        else:
            guidance.append(
                "- **Architecture Checklist**: Separate pure ML/business logic (`ml_engine.py`) from HTTP transport "
                "(`app.py`), validate payloads early with explicit status codes, and add a deterministic fallback path "
                "when external APIs are unconfigured."
            )

        guidance.append("\n_Add a Gemini or Groq API key in settings for custom generative code synthesis._")
        return header_note + "\n".join(guidance)

    # General Assistant fallback
    q_lower = message.lower().strip()
    if image_data is not None:
        return _with_weather(
            header_note
            + f"Image `{image_data['filename']}` (`{image_data['mime_type']}`) is attached, "
            "but Vision/OCR analysis requires an active Gemini API key in settings."
        )
    general_reply = answer_general_offline(
        message,
        detected_lang=detected_lang,
        client_datetime=client_datetime,
    )
    if general_reply is not None:
        return _with_weather(header_note + general_reply)
    if weather_info:
        return header_note + weather_info["summary"]
    if _is_weather_query(message, mode):
        return header_note + (
            "Live weather service is temporarily unreachable right now. Please try again in a moment."
        )

    parts: List[str] = []
    if citations:
        synthesized = _extract_top_sentences(message, citations, limit=2)
        parts.append("**Grounded Knowledge Base Answer (Local NLP):**")
        if synthesized:
            parts.extend(f"- {line}" for line in synthesized)
        parts.append("\n**Matched Citations:**")
        for item in citations[:3]:
            parts.append(f"- **{item['citation']}** (`{item['confidence']}%`): {item['passage']}")
    if data_insights and any(
        k in q_lower for k in ("data", "csv", "chart", "stat", "row", "column", "correl", "dataset", "missing", "mean")
    ):
        parts.append(_synthesize_data_insights(message, data_insights))

    if not parts:
        doc_count = len(kb.documents)
        chunk_count = kb.rag.get_status()["total_chunks"]
        parts.append(
            f"CortexAI Local NLP Engine is online (`{doc_count}` file(s), `{chunk_count}` indexed chunk(s)).\n\n"
            "- Upload `.pdf`, `.txt`, or `.md` files for page-cited **Document RAG**.\n"
            "- Upload `.csv` files for **Data Analyst** stats and Chart.js visualizations.\n"
            "- Provide a `GEMINI_API_KEY` or `GROQ_API_KEY` (via `.env` or UI settings) to enable full generative LLM synthesis."
        )

    return _with_weather(header_note + "\n\n".join(parts))


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err: RequestEntityTooLarge):
    return jsonify({"error": "File exceeds the 10 MB upload limit."}), 413


@app.route("/", methods=["GET"])
def index():
    """Render the primary CortexAI workspace UI."""
    _get_session_id()
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    """Lightweight health check endpoint for Render and monitoring."""
    return jsonify({"status": "ok", "service": "CortexAI"})


@app.route("/api/test-key", methods=["POST"])
def test_key():
    """Verify a Gemini or Groq API key directly against fast chat models."""
    payload = request.get_json(silent=True) or {}
    raw_key = _normalize_api_key(payload.get("api_key"))
    if not raw_key:
        return jsonify({"status": "error", "ok": False, "error": "API key is empty."}), 400

    provider, resolved_key = _resolve_llm_credentials(raw_key, payload.get("provider"))
    if not resolved_key:
        return jsonify({"status": "error", "ok": False, "error": "Invalid API key."}), 400

    if provider == "groq":
        try:
            _, active_groq_model = _call_groq_api(
                resolved_key,
                "Reply briefly.",
                "Reply OK",
                [],
                max_tokens=128,
                temperature=0,
                return_model=True,
            )
            return jsonify(
                {
                    "status": "ok",
                    "ok": True,
                    "provider": "groq",
                    "model": active_groq_model,
                    "message": f"Connected: {active_groq_model}",
                }
            )
        except Exception as exc:
            return jsonify(
                {
                    "status": "error",
                    "ok": False,
                    "provider": "groq",
                    "error": _redact_api_keys(str(exc)),
                }
            )

    # Test Gemini against fast chat models
    test_models = DEFAULT_GEMINI_MODELS
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": resolved_key,
    }
    test_payload = {
        "contents": [{"role": "user", "parts": [{"text": "Reply OK"}]}],
        "generationConfig": {"maxOutputTokens": 8, "temperature": 0},
    }
    last_error = "Unable to connect to Gemini API."

    for model in test_models:
        url = _get_gemini_generate_url(model)
        try:
            resp = requests.post(url, headers=headers, json=test_payload, timeout=(10, 15))
        except requests.exceptions.Timeout:
            last_error = f"{model} timed out"
            continue
        except requests.RequestException as exc:
            last_error = _redact_api_keys(str(exc))
            continue

        if resp.status_code == 200:
            _set_cached_working_model(resolved_key, model)
            return jsonify(
                {
                    "status": "ok",
                    "ok": True,
                    "provider": "gemini",
                    "model": model,
                    "message": f"Connected: {model}",
                }
            )

        last_error = _extract_gemini_error(resp)
        if resp.status_code == 400 and (
            "API_KEY_INVALID" in last_error
            or "API key not valid" in last_error
            or "FAILED_PRECONDITION" in last_error
            or "location is not supported" in last_error.lower()
        ):
            break
        if resp.status_code in (404, 429, 500, 503):
            continue
        break

    return jsonify(
        {
            "status": "error",
            "ok": False,
            "provider": "gemini",
            "error": last_error,
        }
    )


@app.route("/api/upload", methods=["POST"])
def upload_file():
    """Ingest .pdf, .txt, .md, .csv, or image files (<= 10 MB) into the session KB."""
    uploaded = request.files.get("file")
    if uploaded is None:
        files = request.files.getlist("files")
        uploaded = files[0] if files else None

    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "No file provided."}), 400

    filename = secure_filename(uploaded.filename) or "uploaded_file"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return (
            jsonify(
                {
                    "error": f"Unsupported file extension '{ext}'. Allowed: .pdf, .txt, .md, .csv, .png, .jpg, .jpeg, .webp"
                }
            ),
            400,
        )

    raw_bytes = uploaded.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        return jsonify({"error": "File exceeds the 10 MB upload limit."}), 413
    if not raw_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    kb = _get_kb()

    try:
        with store_lock:
            # Replace prior entry with the same filename so re-uploads stay deduplicated.
            existing_ids = [
                did for did, meta in kb.documents.items() if meta["filename"] == filename
            ]
            for old_id in existing_ids:
                kb.documents.pop(old_id, None)
                kb.datasets.pop(old_id, None)
                kb.dataframes.pop(old_id, None)
                kb.images.pop(old_id, None)

            doc_id = uuid.uuid4().hex[:12]
            uploaded_at = datetime.now(timezone.utc).isoformat()

            if ext in IMAGE_EXTENSIONS:
                mime_type = IMAGE_EXTENSIONS[ext]
                b64_data = base64.b64encode(raw_bytes).decode("ascii")
                doc_record = {
                    "id": doc_id,
                    "doc_id": doc_id,
                    "filename": filename,
                    "rag_key": None,
                    "extension": ext,
                    "file_type": "image",
                    "mime_type": mime_type,
                    "size_bytes": len(raw_bytes),
                    "pages_processed": 1,
                    "chunk_count": 0,
                    "uploaded_at": uploaded_at,
                }
                kb.documents[doc_id] = doc_record
                kb.images[doc_id] = {
                    "doc_id": doc_id,
                    "filename": filename,
                    "mime_type": mime_type,
                    "data_base64": b64_data,
                }
                return jsonify(
                    {
                        "status": "ok",
                        "doc_id": doc_id,
                        "filename": filename,
                        "file_type": "image",
                        "mime_type": mime_type,
                        "chunk_count": 0,
                        "total_chunks": kb.rag.get_status()["total_chunks"],
                        "document": doc_record,
                        "profile": None,
                        "charts": [],
                    }
                )

            if ext == ".csv":
                df = kb.tabular._load_csv(raw_bytes, filename=filename)
                analysis = kb.tabular.analyze_dataframe(df, filename=filename)
                rag_digest = _build_csv_rag_text(analysis)
                ingest_meta = kb.rag.ingest_bytes(
                    rag_digest.encode("utf-8"),
                    filename=f"{filename}.txt",
                )
                # Keep canonical filename in document record, track internal RAG key for cleanup.
                doc_record = {
                    "id": doc_id,
                    "doc_id": doc_id,
                    "filename": filename,
                    "rag_key": f"{filename}.txt",
                    "extension": ext,
                    "file_type": "csv",
                    "size_bytes": len(raw_bytes),
                    "pages_processed": 1,
                    "chunk_count": ingest_meta["chunks_added"],
                    "row_count": analysis["row_count"],
                    "column_count": analysis["column_count"],
                    "uploaded_at": uploaded_at,
                }
                kb.documents[doc_id] = doc_record
                kb.datasets[doc_id] = analysis
                kb.dataframes[doc_id] = df

                return jsonify(
                    {
                        "status": "ok",
                        "doc_id": doc_id,
                        "filename": filename,
                        "chunk_count": doc_record["chunk_count"],
                        "total_chunks": ingest_meta["total_chunks"],
                        "document": doc_record,
                        "profile": analysis,
                        "charts": analysis["charts"],
                    }
                )

            ingest_meta = kb.rag.ingest_bytes(raw_bytes, filename=filename)
            doc_record = {
                "id": doc_id,
                "doc_id": doc_id,
                "filename": filename,
                "rag_key": filename,
                "extension": ext,
                "file_type": "document",
                "size_bytes": len(raw_bytes),
                "pages_processed": ingest_meta["pages_processed"],
                "chunk_count": ingest_meta["chunks_added"],
                "uploaded_at": uploaded_at,
            }
            kb.documents[doc_id] = doc_record

            return jsonify(
                {
                    "status": "ok",
                    "doc_id": doc_id,
                    "filename": filename,
                    "chunk_count": doc_record["chunk_count"],
                    "total_chunks": ingest_meta["total_chunks"],
                    "document": doc_record,
                    "profile": None,
                    "charts": [],
                }
            )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Failed to process uploaded file '%s'", filename)
        return jsonify({"error": f"Failed to process file: {exc}"}), 500


@app.route("/api/documents", methods=["GET"])
def list_documents():
    """List active documents and datasets in the current session knowledge base."""
    kb = _get_kb()
    with store_lock:
        docs = []
        for doc_id, doc in kb.documents.items():
            entry = dict(doc)
            if doc_id in kb.datasets:
                entry["profile"] = kb.datasets[doc_id]
                entry["charts"] = kb.datasets[doc_id]["charts"]
            docs.append(entry)

        rag_status = kb.rag.get_status()
        return jsonify(
            {
                "status": "ok",
                "count": len(docs),
                "total_chunks": rag_status["total_chunks"],
                "documents": docs,
            }
        )


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id: str):
    """Remove a document or dataset from the active session knowledge base."""
    kb = _get_kb()
    with store_lock:
        doc = kb.documents.pop(doc_id, None)
        if doc is None:
            return jsonify({"error": f"Document '{doc_id}' not found."}), 404

        rag_key = doc.get("rag_key")
        if rag_key:
            kb.rag.remove_document(rag_key)
        kb.datasets.pop(doc_id, None)
        kb.dataframes.pop(doc_id, None)
        kb.images.pop(doc_id, None)

        return jsonify(
            {
                "status": "ok",
                "deleted_id": doc_id,
                "filename": doc["filename"],
                "total_chunks": kb.rag.get_status()["total_chunks"],
            }
        )


_CASUAL_GREETING_RE = re.compile(
    r"^(hi+|hii+|hello+|hey+|heyy+|namaste|hola|yo+|sup|hiya|good\s+(morning|afternoon|evening|night)|"
    r"kaise\s+(ho|hain)|kya\s+haal(?:\s+hai)?|how\s+are\s+you)"
    r"(\s+(bro|dude|mate|buddy|there|cortexai|ai|sir|maam|friend|all|everyone|bhai|yaar))?[!?.]*$",
    re.IGNORECASE,
)


def _filter_and_dedupe_citations(
    citations: List[Dict[str, Any]],
    message: str,
) -> List[Dict[str, Any]]:
    """Deduplicate (filename, page) citations and suppress low-relevance (<12%) noise."""
    if not citations or _CASUAL_GREETING_RE.fullmatch((message or "").strip()):
        return []

    best_by_page: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    for cit in citations:
        conf = float(cit.get("confidence", 0.0))
        is_fallback = cit.get("tag") == "Context Fallback"
        if not is_fallback and conf < 12.0:
            continue
        key = (str(cit.get("filename") or ""), cit.get("page"))
        existing = best_by_page.get(key)
        if existing is None or conf > float(existing.get("confidence", 0.0)):
            best_by_page[key] = cit

    return list(best_by_page.values())


@app.route("/api/chat", methods=["POST"])
def chat():
    """Multi-mode hybrid RAG + ML + Vision + LLM chat endpoint with local NLP fallback."""
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    mode = _normalize_mode(payload.get("mode"))
    history = payload.get("history") if isinstance(payload.get("history"), list) else []
    detected_lang, lang_label = _detect_language(message)
    credential_chain = _resolve_credential_chain(payload)

    try:
        inline_image = _parse_image_payload(payload.get("image"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    kb = _get_kb()
    with store_lock:
        if mode == "Document RAG" and not _CASUAL_GREETING_RE.fullmatch(message):
            citations = _filter_and_dedupe_citations(kb.rag.query(message, top_k=4), message)
        else:
            citations = []

        data_insights = _format_dataset_insights(kb.datasets)
        csv_query_contexts: List[str] = []
        active_charts: List[Dict[str, Any]] = []
        if mode == "Data Analyst":
            for doc_id, df in kb.dataframes.items():
                fname = kb.documents.get(doc_id, {}).get("filename", "dataset.csv")
                csv_query_contexts.append(kb.tabular.build_query_context(df, message, filename=fname))
                active_charts.extend(kb.tabular.generate_query_charts(df, message))

        if inline_image is not None:
            # Persist latest payload image in session so follow-up questions keep visual context.
            kb.images["__latest__"] = inline_image
            active_image = inline_image
        elif kb.images:
            active_image = list(kb.images.values())[-1]
        else:
            active_image = None

        kb_status = {
            "document_count": len(kb.documents),
            "total_chunks": kb.rag.get_status()["total_chunks"],
            "dataset_count": len(kb.datasets),
            "image_count": len([k for k in kb.images if k != "__latest__"]) + (1 if inline_image else 0),
        }

    client_datetime = str(payload.get("client_datetime") or "").strip()
    if not client_datetime:
        client_datetime = get_ist_datetime_str()

    weather_info = None
    if _is_weather_query(message, mode):
        weather_city = _extract_weather_city(message, mode) or _detect_user_city()
        weather_info = _fetch_live_weather(weather_city)

    context_block = _build_context_block(
        mode,
        citations,
        data_insights,
        weather_info=None,  # Injected directly into system_prompt below
        csv_query_contexts=csv_query_contexts,
    )
    language_rule = (
        f"Reply naturally in the exact language and script of the user's message (detected: {lang_label})."
    )
    weather_prompt_line = f"{weather_info['summary']}\n" if weather_info else ""
    system_prompt = (
        f"Current Date, Day & Time: {client_datetime}\n"
        f"{weather_prompt_line}"
        f"Language Policy: {language_rule}\n\n"
        f"{MODE_SYSTEM_PROMPTS[mode]}"
    )
    augmented_user_prompt = (
        f"Context:\n{context_block}\n\nUser Question:\n{message}"
        if context_block
        else message
    )

    client_direct_gemini = bool(payload.get("client_direct_gemini"))
    llm_context: Optional[Dict[str, Any]] = None
    if client_direct_gemini:
        llm_context = {
            "contents": _build_gemini_contents(
                system_prompt,
                augmented_user_prompt,
                history,
                image_data=active_image,
            ),
            "candidate_models": ["gemini-2.5-flash", *DEFAULT_GEMINI_MODELS],
            "safetySettings": GEMINI_SAFETY_SETTINGS,
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 1024},
        }
        # Preserve deduplicated model order while keeping gemini-2.5-flash prioritized cleanly.
        seen_models: set[str] = set()
        llm_context["candidate_models"] = [
            m for m in llm_context["candidate_models"]
            if m and not (m in seen_models or seen_models.add(m))
        ]

    reply_text: Optional[str] = None
    engine_used = "local-nlp"
    llm_error: Optional[str] = None
    fallback_reasons: List[str] = []

    if not client_direct_gemini:
        # Prefer Gemini credentials first when an image is attached so inline_data Vision/OCR runs cleanly.
        if active_image is not None and len(credential_chain) > 1:
            credential_chain = sorted(
                credential_chain,
                key=lambda item: 0 if item[0] == "gemini" else 1,
            )

        for prov, key in credential_chain:
            if prov == "gemini":
                try:
                    reply_text, active_model = _call_gemini_api(
                        key,
                        system_prompt,
                        augmented_user_prompt,
                        history,
                        image_data=active_image,
                    )
                    engine_used = active_model
                    break
                except Exception as exc:
                    safe_exc = _redact_api_keys(str(exc))
                    logger.warning("Gemini API call failed, checking failover: %s", safe_exc)
                    llm_error = safe_exc
                    fallback_reasons.append(f"Gemini: {safe_exc}")
            elif prov == "groq":
                if active_image is not None:
                    logger.info("Skipping Groq for multimodal image query; checking failover.")
                    msg_reason = "Image vision requires a Gemini API key"
                    llm_error = msg_reason
                    fallback_reasons.append(f"Groq: {msg_reason}")
                    continue
                try:
                    reply_text = _call_groq_api(key, system_prompt, augmented_user_prompt, history)
                    engine_used = "groq"
                    break
                except Exception as exc:
                    safe_exc = _redact_api_keys(str(exc))
                    logger.warning("Groq API call failed, checking failover: %s", safe_exc)
                    llm_error = safe_exc
                    fallback_reasons.append(f"Groq: {safe_exc}")

    fallback_reason = " | ".join(fallback_reasons) if reply_text is None and fallback_reasons else None

    if reply_text is None:
        reply_text = _local_nlp_fallback(
            message=message,
            mode=mode,
            citations=citations,
            data_insights=data_insights,
            kb=kb,
            llm_error=llm_error,
            client_datetime=client_datetime,
            weather_info=weather_info,
            image_data=active_image,
            detected_lang=detected_lang,
        )

    resp_payload: Dict[str, Any] = {
        "status": "ok",
        "reply": reply_text,
        "mode": mode,
        "engine": engine_used,
        "fallback_reason": fallback_reason,
        "detected_lang": detected_lang,
        "citations": citations,
        "data_insights": data_insights,
        "charts": active_charts if mode == "Data Analyst" else [],
        "kb_status": kb_status,
    }
    if llm_context is not None:
        resp_payload["llm_context"] = llm_context

    return jsonify(resp_payload)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
