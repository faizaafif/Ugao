"""The farming assistant chat used by the Streamlit app.

Each question first goes through a quick topic check (farming or not). Off-topic questions get a
fixed, translated refusal; farming questions are answered by the model, with the detection on
screen as context. Questions and answers are stored in the chat_messages table."""
import threading
import time

from backend import config, db
from backend.detection import InvalidInput
from plant_info_i18n import LANGUAGES
from services.chat import (DEFAULT_MODEL, DEFAULT_URL, MAX_HISTORY, MAX_QUESTION_CHARS, REFUSALS, ChatUnavailable,
                           OllamaChat, build_messages, build_topic_messages, fallback_answer, is_greeting)

INTERRUPTED = {"en": "(The answer was cut off because the chat assistant stopped responding.)",
               "hi": "(चैट सहायक के रुक जाने के कारण उत्तर अधूरा रह गया।)",
               "mr": "(चॅट सहाय्यक थांबल्यामुळे उत्तर अपूर्ण राहिले.)"}
STOPPED = {"en": "(The answer was stopped before it finished, for example because the page was changed. "
                 "Please ask again.)",
           "hi": "(पेज बदलने जैसे कारण से उत्तर पूरा होने से पहले रुक गया। कृपया फिर से पूछें।)",
           "mr": "(पान बदलल्यासारख्या कारणामुळे उत्तर पूर्ण होण्याआधीच थांबले. कृपया पुन्हा विचारा.)"}

_warm = {"at": 0.0}
_warm_lock = threading.Lock()


def warm_up_in_background(every_seconds=600):
    """Start loading the chat model so the farmer's first question is answered quickly.
    Runs at most once per `every_seconds` (the model stays loaded for 15 minutes)."""
    with _warm_lock:
        if time.time() - _warm["at"] < every_seconds:
            return
        _warm["at"] = time.time()
    threading.Thread(target=lambda: get_client().warm_up(), name="ugao-chat-warmup", daemon=True).start()


def get_client():
    return OllamaChat(config.setting("OLLAMA_URL", DEFAULT_URL), config.setting("OLLAMA_MODEL", DEFAULT_MODEL))


def status():
    s = get_client().status()
    return {**s, "model": config.setting("OLLAMA_MODEL", DEFAULT_MODEL)}


def _prepare(user_id, detection_id, message, language, context_id=None, guest_history=None, context_record=None):
    """user_id: the logged-in user, or None for a guest (nothing is stored for guests).
    detection_id: the conversation the messages are stored in (None = the user's app-wide chat).
    context_id: one of the user's detections that is on screen, given to the model as context.
    guest_history / context_record: for guests, the conversation so far and the result on screen,
    both kept by the app in the browser session."""
    message = (message or "").strip()
    if not message:
        raise InvalidInput("Type a question first.")
    if len(message) > MAX_QUESTION_CHARS:
        raise InvalidInput(f"Please keep the question under {MAX_QUESTION_CHARS} characters.")
    if language not in LANGUAGES:
        raise InvalidInput(f"Language must be one of: {', '.join(LANGUAGES)}.")
    if user_id is None:
        if detection_id is not None or context_id is not None:
            raise InvalidInput("Log in to chat about saved results.", status=401)
        record, history = context_record, list(guest_history or [])[-MAX_HISTORY:]
    else:
        for did in {detection_id, context_id} - {None}:
            if db.get_detection(user_id, did) is None:
                raise InvalidInput(f"Detection {did} does not exist.", status=404)
        ctx = context_id if context_id is not None else detection_id
        record = db.get_detection(user_id, ctx) if ctx is not None else None
        history = db.list_chat_messages(user_id, detection_id, limit=MAX_HISTORY)
    msgs = build_messages(message, language, record, history)
    label = f"{record['plant']} - {record['condition']}" if record else None
    topic = None if is_greeting(message) else build_topic_messages(message, record is not None, history, label)
    if user_id is not None:
        db.add_chat_message(user_id, detection_id, "user", message, language)
    return record, msgs, topic


def off_topic(client, topic_msgs):
    """True only when the topic check clearly says 'not farming'. Greetings skip the check
    (topic_msgs is None). If the check cannot run, the question is treated as farming, so a farmer
    is never blocked by a failed check."""
    return topic_msgs is not None and client.is_farming(topic_msgs) is False


def clear(user_id, detection_id=None):
    """Delete one of a user's conversations (None = the app-wide conversation)."""
    return db.delete_chat_messages(user_id, detection_id)


def ask(user_id, detection_id, message, language="en", context_id=None, guest_history=None, context_record=None):
    """Answer in one piece. Returns the assistant message (stored for logged-in users), whose 'source'
    is 'llm', 'refused' (not a farming question) or 'fallback' (chat model unavailable)."""
    record, msgs, topic = _prepare(user_id, detection_id, message, language, context_id, guest_history, context_record)
    client, reason = get_client(), None
    try:
        if off_topic(client, topic):
            text, source = REFUSALS[language], "refused"
        else:
            text, source = client.reply(msgs), "llm"
    except ChatUnavailable as e:
        text, source = fallback_answer(language, record), "fallback"
        reason = str(e)
    if user_id is None:
        return {"role": "assistant", "content": text, "language": language, "source": source,
                "detection_id": None, "reason": reason}
    saved = db.add_chat_message(user_id, detection_id, "assistant", text, language, source)
    return {**saved, "reason": reason}


def ask_stream(user_id, detection_id, message, language="en", context_id=None, guest_history=None,
               context_record=None):
    """Validate now, then return a generator that yields the answer in pieces (stored at the end for
    logged-in users). If the model is unavailable before it writes anything, the generator yields the
    translated fallback text instead."""
    record, msgs, topic = _prepare(user_id, detection_id, message, language, context_id, guest_history, context_record)

    def gen():
        pieces, source = [], "llm"
        client = get_client()
        try:
            if off_topic(client, topic):
                source = "refused"
                pieces.append(REFUSALS[language])
                yield REFUSALS[language]
                return
            for piece in client.stream(msgs):
                pieces.append(piece)
                yield piece
        except GeneratorExit:
            # the reader stopped early (page changed, new question): keep what exists, marked as stopped
            pieces.append(("\n\n" if pieces else "") + STOPPED[language])
            source = "stopped"
            raise
        except ChatUnavailable:
            if pieces:
                note = "\n\n" + INTERRUPTED[language]
                pieces.append(note)
                yield note
            else:
                source = "fallback"
                text = fallback_answer(language, record)
                pieces.append(text)
                yield text
        finally:
            if pieces and user_id is not None:
                db.add_chat_message(user_id, detection_id, "assistant", "".join(pieces), language, source)

    return gen()
