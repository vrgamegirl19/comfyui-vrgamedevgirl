"""Word timings for a song's vocals from ElevenLabs Scribe, without SDK dependencies."""

import json
import math
import os
import subprocess
import tempfile
import uuid
from typing import Any, Dict, List
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .audio import _find_ffmpeg_path
from .elevenlabs import validate_api_key

SCRIBE_URL = "https://api.elevenlabs.io/v1/speech-to-text"
SCRIBE_MODEL = "scribe_v2"
_MAX_REPLY_BYTES = 16 * 1024 * 1024
_MAX_WORDS = 20000


def clean_timed_words(value: Any) -> List[Dict[str, Any]]:
    """``[{text, start, end}]`` in time order from a Scribe reply or from words a caller sent.

    Entries that are not words (Scribe's ``spacing`` and ``audio_event``), have no text or have no usable start are dropped.
    """
    words: List[Dict[str, Any]] = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict) or str(item.get("type") or "word") != "word":
            continue
        text = str(item.get("text") or "").strip()
        try:
            start = float(item.get("start"))
            end = float(item.get("end") if item.get("end") is not None else start)
        except (TypeError, ValueError):
            continue
        if not text or not math.isfinite(start) or not math.isfinite(end) or start < 0:
            continue
        words.append({"text": text, "start": round(start, 3), "end": round(max(start, end), 3)})
    words.sort(key=lambda word: (word["start"], word["end"]))
    return words[:_MAX_WORDS]


def _upload_bytes(audio_path: str) -> bytes:
    """The audio as a mono MP3, which uploads much faster than a WAV."""
    with tempfile.TemporaryDirectory() as folder:
        target = os.path.join(folder, "upload.mp3")
        result = subprocess.run(
            [_find_ffmpeg_path(), "-v", "error", "-y", "-i", audio_path, "-vn", "-ac", "1", "-b:a", "128k", target],
            capture_output=True, check=False,
        )
        if result.returncode != 0 or not os.path.isfile(target):
            raise ValueError("ffmpeg could not prepare the audio for ElevenLabs.")
        with open(target, "rb") as handle:
            return handle.read()


def _error_message(error: HTTPError) -> str:
    """Explain a refused call without exposing the response body or the key."""
    status = ""
    try:
        detail = json.loads(error.read(8192)).get("detail")
        if isinstance(detail, dict):
            status = str(detail.get("status") or "")
    except (OSError, ValueError, UnicodeError, AttributeError):
        pass
    finally:
        error.close()
    if status == "missing_permissions":
        return "The ElevenLabs key does not have Speech to Text access"
    if status == "quota_exceeded":
        return "The ElevenLabs account is out of credits"
    if status == "invalid_api_key":
        return "ElevenLabs reports an invalid API key"
    return f"ElevenLabs refused the transcription (HTTP {error.code})"


def transcribe_words(api_key: str, audio_path: str) -> List[Dict[str, Any]]:
    """Send the audio to Scribe and return its timed words. This uses the account's credits."""
    key = validate_api_key(api_key)
    boundary = "----vrgdg" + uuid.uuid4().hex
    fields = {"model_id": SCRIBE_MODEL, "timestamps_granularity": "word", "tag_audio_events": "false", "diarize": "false"}
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode("utf-8")
        for name, value in fields.items()
    )
    body += (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="vocals.mp3"\r\n'
        "Content-Type: audio/mpeg\r\n\r\n"
    ).encode("utf-8") + _upload_bytes(audio_path) + f"\r\n--{boundary}--\r\n".encode("utf-8")
    request = Request(SCRIBE_URL, data=body, method="POST", headers={
        "xi-api-key": key, "Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/json",
    })
    try:
        with urlopen(request, timeout=600) as response:
            raw = response.read(_MAX_REPLY_BYTES + 1)
        if len(raw) > _MAX_REPLY_BYTES:
            raise ValueError("ElevenLabs returned an oversized transcript.")
        data = json.loads(raw)
    except HTTPError as exc:
        raise ValueError(_error_message(exc)) from None
    except (URLError, TimeoutError, OSError):
        raise ValueError("Could not connect to ElevenLabs") from None
    except (json.JSONDecodeError, UnicodeError):
        raise ValueError("ElevenLabs returned an invalid transcript") from None
    words = clean_timed_words(data.get("words") if isinstance(data, dict) else None)
    if not words:
        raise ValueError("ElevenLabs heard no words in the audio")
    return words
