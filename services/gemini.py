"""Google Gemini as the chat model (cloud), with the same interface as services.chat.OllamaChat:
status(), warm_up(), reply(), stream() and is_farming().

Uses the Gemini REST API directly (no extra package). The same prompt and guardrails as the local
model are used (services/chat.py). Gemini writes Marathi and Hindi well, so no translation step is
needed. Questions, the detection on screen and the page context are sent to Google; nothing that
identifies the farmer (name, email) is sent.

Settings (environment or .streamlit/secrets.toml):
    GEMINI_API_KEY   the key; without it the local model is used
    GEMINI_MODEL     default gemini-3.5-flash-lite (about 1-2 s per answer; measured)
"""
import json
import threading
import time

import requests

from services.chat import ChatUnavailable, MAX_ANSWER_TOKENS, guarded_stream, repetition_cut

API = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
TEMPERATURE = 0.3
FAILURE_MEMORY = 600      # seconds a model that refused to answer (bad key, unknown model) is skipped

# A model that refused to generate (HTTP 400-404) is remembered, so status() reports it and the chat
# goes straight to the local model instead of asking Gemini again for every question.
_failed = {}              # model -> (time, reason)
_failed_lock = threading.Lock()


def thinking_config(model):
    """Gemini models "think" before answering by default, which costs time (measured: 2.5 s instead of
    1.3 s for gemini-3.5-flash-lite). A short farming answer does not need it. Gemini 2.5 Flash turns it
    off with a zero budget; Gemini 3 and later use the lowest thinking level."""
    if "2.5-flash" in model:
        return {"thinkingBudget": 0}
    if model.startswith(("gemini-3", "gemini-4")) or model.endswith("-latest"):
        return {"thinkingLevel": "minimal"}
    return None


def to_request(messages, temperature=TEMPERATURE, max_tokens=MAX_ANSWER_TOKENS, thinking=None):
    """Convert chat messages (system/user/assistant) to a Gemini generateContent request.
    The system messages become the system instruction; 'assistant' becomes 'model'; neighbouring
    messages of the same role are joined, and the conversation starts with the user, as Gemini
    expects."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    contents = []
    for m in messages:
        if m["role"] not in ("user", "assistant"):
            continue
        role = "model" if m["role"] == "assistant" else "user"
        if not contents and role == "model":
            continue
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += "\n\n" + m["content"]
        else:
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
    config = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if thinking:
        config["thinkingConfig"] = thinking
    body = {"contents": contents, "generationConfig": config}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    return body


def _text_of(payload):
    """The text of a generateContent response (or of one streamed piece)."""
    cands = payload.get("candidates") or []
    if not cands:
        reason = (payload.get("promptFeedback") or {}).get("blockReason")
        if reason:
            raise ChatUnavailable(f"Gemini did not answer this question (blocked: {reason}).")
        return ""
    parts = (cands[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


class GeminiChat:
    provider = "gemini"

    def __init__(self, api_key, model=DEFAULT_MODEL, session=None, timeout=(5, 90)):
        self.api_key, self.model = api_key, model
        self._http = session or requests.Session()
        self._timeout = timeout
        self._thinking = thinking_config(model)

    def _body(self, messages, temperature=TEMPERATURE, max_tokens=MAX_ANSWER_TOKENS):
        return to_request(messages, temperature, max_tokens, self._thinking)

    def _headers(self):
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def _error(self, status):
        if status == 429:
            return ChatUnavailable("The Gemini usage limit has been reached. Please try again later.")
        if status in (400, 401, 403):
            return ChatUnavailable(f"Gemini refused the request (HTTP {status}). Check GEMINI_API_KEY and GEMINI_MODEL.")
        if status == 404:
            return ChatUnavailable(f"The Gemini model '{self.model}' was not found. Check GEMINI_MODEL.")
        return ChatUnavailable(f"Gemini returned an error (HTTP {status}).")

    def _post(self, method, body, stream=False):
        url = f"{API}/models/{self.model}:{method}" + ("?alt=sse" if stream else "")
        try:
            r = self._http.post(url, headers=self._headers(), json=body, timeout=self._timeout, stream=stream)
            if r.status_code == 400 and "thinkingConfig" in body["generationConfig"]:
                r.close()                      # this model does not accept the thinking setting: retry without
                self._thinking = None
                body["generationConfig"].pop("thinkingConfig")
                r = self._http.post(url, headers=self._headers(), json=body, timeout=self._timeout, stream=stream)
        except requests.RequestException:
            raise ChatUnavailable("Gemini could not be reached (no internet connection?).") from None
        if r.status_code != 200:
            r.close()
            error = self._error(r.status_code)
            if r.status_code in (400, 401, 403, 404):
                with _failed_lock:
                    _failed[self.model] = (time.time(), str(error))
            raise error
        return r

    def _recent_failure(self):
        with _failed_lock:
            at, reason = _failed.get(self.model, (0.0, ""))
        return reason if time.time() - at < FAILURE_MEMORY else None

    def status(self):
        """{"available": bool, "reason": str}: checks the key and model (no answer is generated), and
        whether the model refused to answer in the last FAILURE_MEMORY seconds."""
        failure = self._recent_failure()
        if failure:
            return {"available": False, "reason": failure}
        try:
            r = self._http.get(f"{API}/models/{self.model}", headers=self._headers(), timeout=5)
        except requests.RequestException:
            return {"available": False, "reason": "Gemini could not be reached (no internet connection?)."}
        if r.status_code != 200:
            return {"available": False, "reason": str(self._error(r.status_code))}
        return {"available": True, "reason": ""}

    def warm_up(self):
        """Nothing to load: the model runs at Google."""

    def reply(self, messages, long_context=False):
        if self._recent_failure():
            raise ChatUnavailable(self._recent_failure())
        r = self._post("generateContent", self._body(messages))
        try:
            text = _text_of(r.json()).strip()
        except ValueError:
            raise ChatUnavailable("Gemini returned an unreadable answer.") from None
        cut = repetition_cut(text)
        if cut is not None:
            text = text[:cut].rstrip()
        if not text:
            raise ChatUnavailable("Gemini returned an empty answer.")
        return text

    def is_farming(self, messages):
        """The YES/NO topic check. True/False, or None when the check could not run."""
        if self._recent_failure():
            return None
        body = self._body(messages, temperature=0, max_tokens=5 if self._thinking else 256)
        try:
            r = self._post("generateContent", body)
            word = _text_of(r.json()).strip().upper()
        except (ChatUnavailable, ValueError):
            return None
        if word.startswith("YES"):
            return True
        if word.startswith("NO"):
            return False
        return None

    def stream(self, messages, long_context=False):
        """Yield the answer in pieces (server-sent events), with the same repetition guard as Ollama."""
        if self._recent_failure():
            raise ChatUnavailable(self._recent_failure())
        r = self._post("streamGenerateContent", self._body(messages), stream=True)

        def chunks():
            try:
                for line in r.iter_lines():
                    if not line:
                        continue
                    line = line.decode("utf-8") if isinstance(line, bytes) else line
                    if not line.startswith("data:"):
                        continue
                    try:
                        payload = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    if payload.get("error"):
                        raise ChatUnavailable(f"Gemini failed: {payload['error'].get('message', 'unknown error')}")
                    yield _text_of(payload)
            except requests.RequestException:
                raise ChatUnavailable("The connection to Gemini was lost.") from None
            finally:
                r.close()

        yield from guarded_stream(chunks())
