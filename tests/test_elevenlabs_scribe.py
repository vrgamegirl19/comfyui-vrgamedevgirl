"""ElevenLabs Scribe word timings, and how the timestamp node and graph use words that are already timed."""

import importlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

scribe = importlib.import_module(f"{ROOT.name}.builder.elevenlabs_scribe")
lyrics = importlib.import_module(f"{ROOT.name}.general.lyrics")
utility_workflows = importlib.import_module(f"{ROOT.name}.runner.utility_workflows")

WORDS = [
    {"text": "Slide", "start": 2.0, "end": 2.4}, {"text": "in", "start": 2.5, "end": 2.6},
    {"text": "the", "start": 2.7, "end": 2.8}, {"text": "rooms", "start": 2.9, "end": 3.4},
    {"text": "I", "start": 12.0, "end": 12.2}, {"text": "get", "start": 12.3, "end": 12.6},
]


class ScribeTests(unittest.TestCase):
    def call(self, reply=None, error=None):
        def fake_urlopen(request, timeout):
            self.request = request
            if error:
                raise error
            return io.BytesIO(json.dumps(reply).encode())

        with patch.object(scribe, "urlopen", fake_urlopen), patch.object(scribe, "_upload_bytes", return_value=b"MP3"):
            return scribe.transcribe_words("xi-test", "vocals.wav")

    def test_only_words_come_back(self):
        words = self.call({"words": [
            {"text": "hold", "start": 1.0, "end": 1.5, "type": "word"},
            {"text": " ", "start": 1.5, "end": 1.6, "type": "spacing"},
            {"text": "(drums)", "start": 1.6, "end": 2.0, "type": "audio_event"},
        ]})
        self.assertEqual(words, [{"text": "hold", "start": 1.0, "end": 1.5}])
        self.assertEqual(self.request.full_url, "https://api.elevenlabs.io/v1/speech-to-text")
        self.assertIn(b'name="model_id"\r\n\r\nscribe_v2', self.request.data)
        self.assertIn(b'filename="vocals.mp3"', self.request.data)

    def test_errors_never_carry_the_key_or_the_body(self):
        body = io.BytesIO(b'{"detail": {"status": "quota_exceeded", "message": "xi-test secret"}}')
        with self.assertRaises(ValueError) as raised:
            self.call(error=HTTPError(scribe.SCRIBE_URL, 401, "no", {}, body))
        self.assertEqual(str(raised.exception), "The ElevenLabs account is out of credits")

    def test_silence_is_an_error(self):
        with self.assertRaises(ValueError):
            self.call({"words": []})


class TimedWordsNodeTests(unittest.TestCase):
    def run_node(self, mode, reference=""):
        audio = {"waveform": torch.zeros(1, 1, 8000 * 20), "sample_rate": 8000}
        # stable_whisper is made unimportable: supplied words must not need it.
        with patch.dict(sys.modules, {"stable_whisper": None}):
            text = lyrics.VRGDG_TimestampedLyricsExtractor().extract_timestamped_lyrics(
                audio, reference_lyrics=reference, segment_mode=mode, timed_words_json=json.dumps(WORDS))[0]
        return json.loads(text)

    def vocal(self, payload):
        return [s for s in payload["segments"] if s["type"] == "vocal"]

    def test_reference_lyrics_keep_their_spelling_on_the_heard_times(self):
        for mode in ("reference_lines", "reference_scene_words", "exact_reference_lines"):
            first, second = self.vocal(self.run_node(mode, "[Verse]\nSlide in the room\nI get"))
            self.assertEqual((first["text"], first["words"][-1]["text"], first["words"][-1]["start"]), ("Slide in the room", "room", 2.9), mode)
            self.assertEqual((second["text"], second["start"]), ("I get", 12.0), mode)

    def test_without_lyrics_the_words_become_lines_at_pauses(self):
        payload = self.run_node("whisper_chunks")
        self.assertEqual([s["text"] for s in self.vocal(payload)], ["Slide in the rooms", "I get"])
        self.assertEqual((payload["mode"], payload["duration"]), ("timed_words", 20.0))


class TimedWordsGraphTests(unittest.TestCase):
    def test_timed_words_replace_vocal_separation_with_silence(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            path = handle.name
        self.addCleanup(Path(path).unlink)
        graph = utility_workflows._build_timestamped_transcribe_api_prompt(
            {"audio_path": path, "timed_words": WORDS, "duration_seconds": 20.0})["prompt"]
        self.assertEqual(graph["28:114"]["class_type"], "EmptyAudio")
        self.assertEqual(graph["28:114"]["inputs"]["duration"], 20.0)
        self.assertEqual(json.loads(graph["962"]["inputs"]["timed_words_json"]), WORDS)
        plain = utility_workflows._build_timestamped_transcribe_api_prompt({"audio_path": path})["prompt"]
        self.assertEqual(plain["28:114"]["class_type"], "VRGDG_GetStems")
        self.assertNotIn("timed_words_json", plain["962"]["inputs"])


if __name__ == "__main__":
    unittest.main()
