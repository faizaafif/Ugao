"""Chatbot tests with a fake Ollama server (no model download needed)."""
import json
import re

import pytest
import requests

from backend import chat as backend_chat, db
from backend.detection import InvalidInput
from ml.data import load_classes
from plant_info_i18n import TRANSLATIONS, disease_text
from services.chat import ChatUnavailable, OllamaChat, build_messages, fallback_answer
from tests.fakes import detect, new_user

DEVANAGARI = re.compile(r"[ऀ-ॿ]")


class FakeResp:
    def __init__(self, status=200, payload=None, lines=None):
        self.status_code, self._payload, self._lines = status, payload, lines or []

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_lines(self):
        yield from self._lines

    def close(self):
        pass


class FakeOllama:
    """Minimal stand-in for the Ollama HTTP API."""

    def __init__(self, models=("llama3.1:8b",), answer="Remove infected leaves.", down=False, cut_after=None,
                 topic="YES"):
        self.models, self.answer, self.down, self.cut_after = models, answer, down, cut_after
        self.topic = topic            # reply to the farming YES/NO check (None = check fails with HTTP 500)
        self.last_payload = None
        self.topic_checks = []

    def get(self, url, timeout=None):
        if self.down:
            raise requests.ConnectionError("refused")
        return FakeResp(payload={"models": [{"name": m} for m in self.models]})

    def post(self, url, json=None, timeout=None, stream=False):
        if self.down:
            raise requests.ConnectionError("refused")
        if json["model"] not in self.models:
            return FakeResp(404, {"error": "model not found"})
        if json.get("options", {}).get("num_predict") == 3:          # the topic check
            self.topic_checks.append(json)
            if self.topic is None:
                return FakeResp(500, {"error": "boom"})
            return FakeResp(payload={"message": {"role": "assistant", "content": self.topic}})
        self.last_payload = json
        if not stream:
            return FakeResp(payload={"message": {"role": "assistant", "content": self.answer}})
        words = self.answer.split(" ")
        lines = []
        for i, w in enumerate(words):
            if self.cut_after is not None and i == self.cut_after:
                lines.append(b'{"error": "model crashed"}')
                break
            lines.append(_json_line({"message": {"content": w + (" " if i < len(words) - 1 else "")}, "done": False}))
        else:
            lines.append(_json_line({"done": True}))
        return FakeResp(lines=lines)


def _json_line(obj):
    return json.dumps(obj).encode()


RECORD = {"crop": "Tomato", "prediction": "Tomato___Late_blight", "confidence": 0.93, "unclear": False,
          "top_k": [{"class": "Tomato___Late_blight", "probability": 0.93},
                    {"class": "Tomato___Early_blight", "probability": 0.05}],
          "severity": {"percent": 12.0, "label": "Moderate", "leaf_found": True},
          "risk": {"score": 71.2, "level": "High"},
          "weather": {"temp_c": 19.0, "humidity": 93.0, "rain_mm": 1.5}, "place": {"name": "Pune"}}


# ------------------------------------------------------------------ translations
def test_every_class_translated_in_hindi_and_marathi():
    for lang in ("hi", "mr"):
        for c in load_classes():
            t = disease_text(c, lang)
            for key in ("name", "description"):
                assert DEVANAGARI.search(t[key]), (lang, c, key)
            assert t["treatment"] and t["prevention"]
            assert all(DEVANAGARI.search(x) for x in t["treatment"] + t["prevention"]), (lang, c)
    assert set(TRANSLATIONS["hi"]) == set(TRANSLATIONS["mr"]) == set(load_classes())


def test_english_text_is_the_default():
    assert disease_text("Tomato___Late_blight", "en")["name"] == "Late Blight"
    assert disease_text("Tomato___healthy", "fr")["name"] == "Healthy"


# ------------------------------------------------------------------ prompt
def test_prompt_contains_rules_result_and_disease_information():
    msgs = build_messages("What should I spray?", "en", RECORD)
    system = msgs[0]["content"]
    assert msgs[0]["role"] == "system" and msgs[-1] == {"role": "user", "content": "What should I spray?"}
    assert "Never give pesticide or fungicide doses" in system and "Reply ONLY in English" in system
    assert "Late Blight" in system and "93% confidence" in system and "High" in system
    assert "Phytophthora infestans" in system and "93% humidity" in system


def test_prompt_language_instructions():
    assert "Write in Hindi using Devanagari" in build_messages("?", "hi", RECORD)[0]["content"]
    mr = build_messages("?", "mr", RECORD)[0]["content"]
    assert "not in Hindi" in mr and DEVANAGARI.search(mr)        # Marathi disease terms included
    with pytest.raises(ValueError):
        build_messages("?", "fr", RECORD)


def test_prompt_flags_unclear_result_and_keeps_recent_history_only():
    rec = RECORD | {"unclear": True}
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(20)]
    msgs = build_messages("next", "en", rec, history)
    assert "UNCLEAR" in msgs[0]["content"]
    assert [m["content"] for m in msgs[1:-1]] == [f"m{i}" for i in range(12, 20)]


def test_general_question_without_detection():
    system = build_messages("When should I sow maize?", "en")[0]["content"]
    assert "DETECTION RESULT" not in system and "Detect page" in system
    assert "already been checked and IS allowed" in system and "Never make up names" in system
    assert "Never give pesticide or fungicide doses" in system             # safety rule always applies


# ------------------------------------------------------------------ Ollama client
def test_status_reports_missing_server_and_model():
    assert OllamaChat(session=FakeOllama(down=True)).status()["available"] is False
    s = OllamaChat(session=FakeOllama(models=("mistral:7b",))).status()
    assert s["available"] is False and "ollama pull llama3.1:8b" in s["reason"]
    assert OllamaChat(session=FakeOllama()).status() == {"available": True, "reason": ""}
    assert OllamaChat(model="llama3.1", session=FakeOllama()).status()["available"] is True


def test_reply_and_stream():
    fake = FakeOllama(answer="Remove infected leaves today.")
    client = OllamaChat(session=fake)
    assert client.reply([{"role": "user", "content": "hi"}]) == "Remove infected leaves today."
    assert fake.last_payload["options"]["temperature"] == 0.3 and fake.last_payload["stream"] is False
    assert "".join(client.stream([{"role": "user", "content": "hi"}])) == "Remove infected leaves today."


def test_unavailable_errors():
    with pytest.raises(ChatUnavailable):
        OllamaChat(session=FakeOllama(down=True)).reply([])
    with pytest.raises(ChatUnavailable, match="ollama pull"):
        OllamaChat(session=FakeOllama(models=())).reply([])


# ------------------------------------------------------------------ fallback
@pytest.mark.parametrize("lang", ["en", "hi", "mr"])
def test_fallback_answer_in_each_language(lang):
    text = fallback_answer(lang, RECORD)
    assert disease_text("Tomato___Late_blight", lang)["name"] in text
    assert "Mancozeb" in text and "KVK" in text
    assert (DEVANAGARI.search(text) is not None) == (lang != "en")
    assert fallback_answer(lang) != text                                # general message without a detection


# ------------------------------------------------------------------ the app's chat (backend.chat)
@pytest.fixture
def user():
    return new_user()


def use_ollama(monkeypatch, fake):
    monkeypatch.setattr(backend_chat, "get_client", lambda: OllamaChat(session=fake))


def status_of(fn, *a, **kw):
    with pytest.raises(InvalidInput) as e:
        fn(*a, **kw)
    return e.value.status


def ask(user, message, **kw):
    return backend_chat.ask(user["id"] if user else None, kw.pop("detection_id", None), message, **kw)


def stream(user, message, **kw):
    return "".join(backend_chat.ask_stream(user["id"] if user else None, kw.pop("detection_id", None), message, **kw))


def test_chat_about_detection_is_stored(user, monkeypatch):
    use_ollama(monkeypatch, FakeOllama(answer="Spray Mancozeb as per the label."))
    det = detect(user)
    body = ask(user, "What should I do?", language="en", detection_id=det["id"])
    assert body["source"] == "llm" and "Mancozeb" in body["content"]
    msgs = db.list_chat_messages(user["id"], det["id"])
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[0]["content"] == "What should I do?"


def test_chat_falls_back_to_translated_information(user, monkeypatch):
    use_ollama(monkeypatch, FakeOllama(down=True))
    det = detect(user)
    body = ask(user, "क्या करें?", language="hi", detection_id=det["id"])
    assert body["source"] == "fallback" and "पछेती झुलसा" in body["content"] and body["reason"]


def test_streamed_answer_is_stored(user, monkeypatch):
    use_ollama(monkeypatch, FakeOllama(answer="Keep leaves dry and remove infected plants."))
    det = detect(user)
    text = stream(user, "Tips?", detection_id=det["id"])
    assert text == "Keep leaves dry and remove infected plants."
    assert db.list_chat_messages(user["id"], det["id"])[-1]["content"] == text


def test_stream_cut_off_keeps_partial_answer_with_note(user, monkeypatch):
    use_ollama(monkeypatch, FakeOllama(answer="one two three four", cut_after=2))
    det = detect(user)
    text = stream(user, "?", detection_id=det["id"])
    assert text.startswith("one two ") and "cut off" in text


def test_answer_stopped_by_the_reader_is_saved_as_stopped(user, monkeypatch):
    use_ollama(monkeypatch, FakeOllama(answer="Late blight spreads fast in wet weather."))
    det = detect(user)
    gen = backend_chat.ask_stream(user["id"], det["id"], "Tell me about it", "en")
    assert next(gen) == "Late "
    gen.close()                                   # e.g. the farmer changed page mid-answer
    last = db.list_chat_messages(user["id"], det["id"])[-1]
    assert last["source"] == "stopped" and last["content"].startswith("Late ") and "ask again" in last["content"]


def test_chat_validation(user, monkeypatch):
    use_ollama(monkeypatch, FakeOllama())
    assert status_of(ask, user, "   ") == 400
    assert status_of(ask, user, "x" * 5000) == 400
    assert status_of(ask, user, "hi", language="fr") == 400
    assert status_of(ask, user, "hi", detection_id=999999) == 404


def test_general_chat_and_status(user, monkeypatch):
    use_ollama(monkeypatch, FakeOllama(answer="Sow after the first good rain."))
    assert backend_chat.status()["available"] is True
    assert ask(user, "When to sow maize?")["detection_id"] is None
    assert db.list_chat_messages(user["id"])[-1]["content"] == "Sow after the first good rain."


def test_app_wide_chat_with_result_on_screen_as_context(user, monkeypatch):
    fake = FakeOllama(answer="Remove infected plants.")
    use_ollama(monkeypatch, fake)
    det = detect(user)
    backend_chat.clear(user["id"])
    assert ask(user, "What now?", context_id=det["id"])["detection_id"] is None   # stored in the app-wide chat
    system = fake.last_payload["messages"][0]["content"]
    assert "DETECTION RESULT" in system and "Late Blight" in system                 # but the result was context
    ask(user, "And tomorrow?")                                                      # no result on screen now
    msgs = fake.last_payload["messages"]
    assert "DETECTION RESULT" not in msgs[0]["content"] and msgs[1]["content"] == "What now?"
    assert status_of(ask, user, "x", context_id=999999) == 404


@pytest.mark.parametrize("lang", ["en", "hi", "mr"])
def test_off_topic_question_gets_fixed_refusal_without_answer_call(user, monkeypatch, lang):
    from services.chat import REFUSALS
    fake = FakeOllama(topic="NO")
    use_ollama(monkeypatch, fake)
    body = ask(user, "Who won the cricket world cup?", language=lang)
    assert body["source"] == "refused" and body["content"] == REFUSALS[lang]
    assert fake.last_payload is None                                 # the model was never asked to answer
    assert stream(user, "Who is Sachin?", language=lang) == REFUSALS[lang]


def test_farming_question_is_answered(user, monkeypatch):
    fake = FakeOllama(topic="YES", answer="PM-KISAN gives eligible farmers 6,000 rupees a year.")
    use_ollama(monkeypatch, fake)
    body = ask(user, "What is PM-KISAN?")
    assert body["source"] == "llm" and "PM-KISAN" in body["content"]
    check = fake.topic_checks[-1]
    assert check["options"]["temperature"] == 0 and "Question: What is PM-KISAN?" in check["messages"][-1]["content"]
    assert "already been checked" in fake.last_payload["messages"][0]["content"]   # answer prompt never refuses


def test_failed_topic_check_does_not_block_the_farmer(user, monkeypatch):
    use_ollama(monkeypatch, FakeOllama(topic=None, answer="Water wheat every 2-3 weeks in winter."))
    assert ask(user, "How often to irrigate wheat?")["source"] == "llm"
    use_ollama(monkeypatch, FakeOllama(topic="Maybe", answer="ok"))
    assert ask(user, "hmm")["source"] == "llm"


def test_greetings_skip_the_topic_check(user, monkeypatch):
    from services.chat import is_greeting
    assert all(is_greeting(g) for g in ["Hello!", "hi", "Namaste", "नमस्ते", "नमस्कार", "Thank you", "धन्यवाद"])
    assert not any(is_greeting(q) for q in ["Hello, who is Sachin?", "hi how do I grow onions", "thanks for nothing at all"])
    fake = FakeOllama(topic="NO", answer="Namaste! How can I help with your farm today?")
    use_ollama(monkeypatch, fake)
    assert ask(user, "Namaste")["source"] == "llm" and fake.topic_checks == []


def test_topic_check_sees_result_context_and_recent_conversation():
    from services.chat import build_topic_messages
    hist = [{"role": "user", "content": "My cow gives less milk"}, {"role": "assistant", "content": "Feed more."}]
    msgs = build_topic_messages("And for goats?", has_result=True, history=hist)
    assert "looking at a crop disease result" in msgs[0]["content"]
    assert "My cow gives less milk" in msgs[1]["content"] and msgs[1]["content"].endswith("Question: And for goats?")


def test_clear_app_wide_chat(user, monkeypatch):
    use_ollama(monkeypatch, FakeOllama())
    ask(user, "hello")
    assert db.list_chat_messages(user["id"])
    backend_chat.clear(user["id"])
    assert db.list_chat_messages(user["id"]) == []


def test_deleting_detection_deletes_its_chat(user, monkeypatch):
    from backend import detection
    use_ollama(monkeypatch, FakeOllama())
    det = detect(user)
    ask(user, "hi", detection_id=det["id"])
    assert db.list_chat_messages(user["id"], det["id"])
    detection.delete_detection(user["id"], det["id"])
    assert db.list_chat_messages(user["id"], det["id"]) == []


# ------------------------------------------------------------------ guests and privacy
def test_guest_can_chat_but_nothing_is_stored(monkeypatch):
    fake = FakeOllama(answer="Rotate crops every season.")
    use_ollama(monkeypatch, fake)
    history = [{"role": "user", "content": "I grow tomatoes"}, {"role": "assistant", "content": "Good."}]
    body = ask(None, "How to avoid blight?", guest_history=history)
    assert body["content"] == "Rotate crops every season." and body.get("id") is None
    assert [m["content"] for m in fake.last_payload["messages"][1:3]] == ["I grow tomatoes", "Good."]
    assert stream(None, "More tips?") == "Rotate crops every season."
    with db.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM chat_messages WHERE user_id IS NULL").fetchone()[0] == 0
    assert status_of(ask, None, "x", detection_id=1) == 401


def test_users_cannot_see_each_others_chat(user, monkeypatch):
    use_ollama(monkeypatch, FakeOllama(answer="ok"))
    other = new_user("Other")
    det = detect(user)
    ask(user, "private question")
    assert db.list_chat_messages(other["id"]) == []
    assert status_of(ask, other, "x", context_id=det["id"]) == 404
    assert status_of(ask, other, "x", detection_id=det["id"]) == 404
    backend_chat.clear(other["id"])
    assert db.list_chat_messages(user["id"])                                # untouched by the other user


# ------------------------------------------------------------------ repetition control
def test_generation_settings_limit_repetition_and_length(user, monkeypatch):
    from services import chat as svc
    fake = FakeOllama(answer="Keep the leaves dry.")
    use_ollama(monkeypatch, fake)
    ask(user, "How do I stop blight?", language="en")
    opts = fake.last_payload["options"]
    assert opts["repeat_penalty"] > 1 and opts["num_predict"] == svc.MAX_ANSWER_TOKENS
    assert opts["num_ctx"] == svc.CONTEXT
    ask(user, "पाणी किती द्यावे?", language="mr")          # answered directly in Marathi: longer context
    assert fake.last_payload["options"]["num_ctx"] == svc.LONG_CONTEXT


def test_repetition_cut_finds_the_third_copy_of_a_sentence():
    from services.chat import repetition_cut
    loop = "Spray the field in the morning. " * 5
    cut = repetition_cut(loop)
    assert loop[:cut].count("Spray the field") == 2
    assert repetition_cut("- Yes.\n- Yes.\n- Yes.\n") is None                    # short lines may repeat
    assert repetition_cut("Remove leaves. Keep dry. Rotate crops.") is None


def test_a_looping_answer_is_stopped(user, monkeypatch):
    sentence = "पाने कोरडी ठेवा आणि रोगट पाने काढून टाका. "
    use_ollama(monkeypatch, FakeOllama(answer="पहिली गोष्ट. " + sentence * 6))
    for text in (stream(user, "काय करू?", language="mr"), ask(user, "पुढे काय?", language="mr")["content"]):
        assert text.count("पाने कोरडी ठेवा") == 2


# ------------------------------------------------------------------ ready-made answers (Marathi)
def test_marathi_treatment_question_uses_the_checked_text(user, monkeypatch):
    fake = FakeOllama()
    use_ollama(monkeypatch, fake)
    det = detect(user)                                                    # Tomato late blight (fake model)
    t = disease_text("Tomato___Late_blight", "mr")
    for fn in (ask, stream):
        out = fn(user, "यावर उपचार काय करावे?", language="mr", detection_id=det["id"])
        text = out["content"] if isinstance(out, dict) else out
        assert all(x in text for x in t["treatment"]) and t["prevention"][0] not in text
    assert fake.last_payload is None and fake.topic_checks == []          # no model call at all
    body = ask(user, "हा रोग पसरू नये म्हणून काय करावे?", language="mr", detection_id=det["id"])
    assert body["source"] == "info" and all(x in body["content"] for x in t["prevention"])


def test_ready_made_answers_only_when_they_fit():
    from services.chat import info_intent
    assert info_intent("उपचार काय?", "mr", RECORD) == ("treatment",)
    assert info_intent("उपचार काय?", "mr", RECORD | {"unclear": True}) == ()     # unclear result: let the model say so
    assert info_intent("उपचार काय?", "mr", None) == ()                           # no result on screen
    assert info_intent("What should I do?", "en", RECORD) == ()                  # English is answered by the model
    assert info_intent("उपचार " + "अ" * 200, "mr", RECORD) == ()                  # long, specific question
    assert info_intent("कांद्याची लागवड कधी करावी?", "mr", RECORD) == ()


# ------------------------------------------------------------------ translate - answer - translate (Marathi)
@pytest.fixture
def fake_translator(monkeypatch):
    from services import translate
    calls = []

    def fake(text, src, tgt):
        calls.append((text, src, tgt))
        return f"<{tgt}>{text}" if text.strip() else text
    monkeypatch.setattr(translate, "available", lambda: True)
    monkeypatch.setattr(translate, "translate", fake)
    monkeypatch.setattr(translate, "translate_line", fake)
    return calls


def test_marathi_question_is_answered_in_english_and_translated_back(user, monkeypatch, fake_translator):
    fake = FakeOllama(answer="Remove infected leaves.\n- Keep the field dry.")
    use_ollama(monkeypatch, fake)
    for fn in (ask, stream):
        out = fn(user, "पाऊस जास्त आहे, काय होईल?", language="mr")
        text = out["content"] if isinstance(out, dict) else out
        assert text == "<mr>Remove infected leaves.\n<mr>- Keep the field dry."
    msgs = fake.last_payload["messages"]
    assert msgs[-1]["content"].startswith("<en>") and "Reply ONLY in English" in msgs[0]["content"]
    assert "<en>पाऊस" in fake.topic_checks[-1]["messages"][-1]["content"]      # topic check sees English
    assert fake.last_payload["options"]["num_ctx"] == 4096                      # English prompt: normal context


def test_hindi_is_still_answered_directly(user, monkeypatch, fake_translator):
    fake = FakeOllama(answer="पत्तियाँ सूखी रखें।")
    use_ollama(monkeypatch, fake)
    assert ask(user, "बारिश में क्या करें?", language="hi")["content"] == "पत्तियाँ सूखी रखें।"
    assert fake_translator == []


def test_translator_failure_falls_back_to_answering_in_marathi(user, monkeypatch):
    from services import translate

    def broken(*a):
        raise translate.TranslatorUnavailable("not downloaded")
    monkeypatch.setattr(translate, "available", lambda: True)
    monkeypatch.setattr(translate, "translate", broken)
    fake = FakeOllama(answer="पाने कोरडी ठेवा.")
    use_ollama(monkeypatch, fake)
    assert ask(user, "पाऊस जास्त आहे, काय होईल?", language="mr")["content"] == "पाने कोरडी ठेवा."
    assert "Reply ONLY in Marathi" in fake.last_payload["messages"][0]["content"]


def test_translate_line_keeps_markdown(monkeypatch):
    from services import translate
    monkeypatch.setattr(translate, "_translate_chunk", lambda text, src, tgt: f"[{text}]")
    assert translate.translate_line("- Remove leaves.", "en", "mr") == "- [Remove leaves.]"
    assert translate.translate_line("**Treatment**", "en", "mr") == "**[Treatment]**"
    assert translate.translate_line("2. Spray **only** as per label.", "en", "mr") == "2. [Spray only as per label.]"
    assert translate.translate_line("   ", "en", "mr") == "   " and translate.translate_line("---", "en", "mr") == "---"
    assert translate.translate("a\n\nb", "en", "en") == "a\n\nb"


def test_farming_glossary_fixes_terms_the_translator_gets_wrong():
    from services.translate import apply_glossary
    assert apply_glossary("कांद्याची लागवड कधी करावी?", "mr", "en") == "onion ची planting कधी करावी?"
    assert apply_glossary("शेणखत किती टाकावे?", "mr", "en") == "cow dung manure किती टाकावे?"
    assert "late blight" in apply_glossary("टोमॅटोवर उशिरा येणारा करपा आला", "mr", "en")      # longest term first
    assert apply_glossary("Late blight needs a Fungicide.", "en", "mr") == "उशिरा येणारा करपा needs a बुरशीनाशक."
    assert apply_glossary("Blighted? Apply a fungicidal wash.", "en", "mr") == "Blighted? Apply a fungicidal wash."
    assert apply_glossary("Water the plants.", "en", "hi") == "Water the plants."          # no Hindi glossary
