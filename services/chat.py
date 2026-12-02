"""Farmer chatbot: one open LLM (Llama 3.1 8B) through a local Ollama server.

The assistant answers farming questions only (crops, diseases, soil, irrigation, weather for
farming, livestock, markets, schemes, ...) and politely declines other topics. When the user is
looking at a detection result, the prompt also
contains that result and the disease information file (plant_info.py and its Hindi/Marathi version),
so answers about the leaf are grounded in that text (retrieval-augmented prompting, as in the
synopsis). The reply language is the one the farmer selects: English, Hindi or Marathi.
If Ollama is not running or the model is missing, `fallback_answer` returns the pre-translated
disease information instead (synopsis: "If the chat fails, show the translated disease information").

Settings (environment or .streamlit/secrets.toml):
    OLLAMA_URL    default http://127.0.0.1:11434
    OLLAMA_MODEL  default llama3.1:8b
"""
import json
import re

import requests

from plant_info import DISEASE_WEATHER, DISEASES
from plant_info_i18n import LANGUAGE_NAMES_EN, disease_text

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "llama3.1:8b"
MAX_HISTORY = 8          # earlier messages sent with each question
MAX_QUESTION_CHARS = 1000

SYSTEM_RULES = """You are Ugao, the friendly farming assistant inside a crop-health app for farmers in India.
Rules:
- Farming questions are ALLOWED. They include: crops, fruits and vegetables and their diseases and pests, the leaf photo result, soil, seeds, sowing, fertiliser and manure, irrigation, weather for farming, harvest and storage, livestock, dairy, cattle, goats, poultry and fish farming (feed, health, milk yield), farm tools and machines, selling produce and crop prices, and government schemes, loans or insurance for farmers (for example PM-KISAN, crop insurance, soil health card).
- The question has already been checked and IS a farming question. Answer it directly and helpfully. Do NOT refuse it and do NOT start with "I can only help with farming".
- {grounding}
- Never invent pesticide doses or mixing rates. Tell the farmer to follow the product label and to ask the local agriculture officer or Krishi Vigyan Kendra (KVK) for doses and for serious outbreaks.
- Never make up names of people, phone numbers, websites or organisations. Only refer the farmer to the local agriculture office, the Krishi Vigyan Kendra (KVK) or a veterinary doctor.
- If you are not sure about a fact (for example a current price or scheme rule), say so and suggest checking with the local agriculture office.
- Use simple words. Keep the answer under 150 words unless the farmer asks for more detail. Use short bullet points for steps.
- Reply ONLY in {language}.{script_note}"""

GROUNDING = {
    True: "The user is looking at the leaf photo result below. For questions about the leaf, the disease or "
          "what to do, base your answer on the DETECTION RESULT and DISEASE INFORMATION below. If the result is "
          "marked unclear, say it may be wrong and suggest a new, clear photo of one leaf.",
    False: "If the user wants to know what is wrong with a plant, suggest the Detect page: choose the crop and "
           "upload a clear photo of one leaf (apple, corn, potato or tomato).",
}

REFUSALS = {
    "en": "Sorry, I can only help with farming, crops and livestock. Please ask me a farming question.",
    "hi": "क्षमा करें, मैं केवल खेती, फसलों और पशुपालन से जुड़े प्रश्नों में मदद कर सकता हूँ। कृपया खेती से जुड़ा प्रश्न पूछें।",
    "mr": "माफ करा, मी फक्त शेती, पिके आणि पशुपालनाशी संबंधित प्रश्नांमध्ये मदत करू शकतो. कृपया शेतीबद्दल प्रश्न विचारा.",
}

SCRIPT_NOTES = {
    "en": "",
    "hi": " Write in Hindi using Devanagari script. Keep pesticide names in English letters.",
    "mr": " Write in Marathi (मराठी) using Devanagari script, not in Hindi. Keep pesticide names in English letters.",
}


class ChatUnavailable(Exception):
    """The LLM cannot answer right now (Ollama not running, model missing, timeout)."""


# ------------------------------------------------------------------ prompt
def disease_context(class_name, lang):
    en = DISEASES[class_name]
    lines = [f"Condition: {en['plant']} - {'Healthy' if class_name.endswith('healthy') else en['name']}",
             f"Cause: {en['cause']}", f"Description: {en['description']}", f"About: {en['about']}",
             "Treatment: " + " | ".join(en["treatment"]), "Prevention: " + " | ".join(en["prevention"])]
    w = DISEASE_WEATHER.get(class_name)
    if w:
        lines.append(f"Favourable weather: {w['temp'][0]}-{w['temp'][1]} deg C, favoured by {w['favoured_by']} weather")
    if lang != "en":
        t = disease_text(class_name, lang)
        lines += [f"Name in {LANGUAGE_NAMES_EN[lang]}: {t['name']}",
                  f"Treatment in {LANGUAGE_NAMES_EN[lang]}: " + " | ".join(t["treatment"]),
                  f"Prevention in {LANGUAGE_NAMES_EN[lang]}: " + " | ".join(t["prevention"])]
    return "\n".join(lines)


def detection_context(rec):
    sev, risk = rec["severity"], rec["risk"]
    lines = [f"Crop selected by the farmer: {rec['crop']}",
             f"Model result: {rec['prediction'].replace('___', ' - ').replace('_', ' ')} "
             f"({100 * rec['confidence']:.0f}% confidence){' - UNCLEAR, photo may need retaking' if rec['unclear'] else ''}",
             f"Other possibilities: " + ", ".join(f"{t['class'].split('___')[1].replace('_', ' ')} "
                                                 f"{100 * t['probability']:.0f}%" for t in rec["top_k"][1:]),
             f"Severity: {sev['label']}" + (f", {sev['percent']:.1f}% of leaf area affected" if sev["leaf_found"] else "")
             + (" (uncertain estimate, may be too low because the leaf could not be separated from the background)"
                if sev.get("uncertain") else ""),
             f"Risk score: {risk['score']:.0f}/100 ({risk['level']})"]
    w, place = rec.get("weather"), rec.get("place")
    if w:
        lines.append(f"Weather at {place['name'] if place else 'the farm'}: {w['temp_c']:.0f} deg C, "
                     f"{w['humidity']:.0f}% humidity, {w['rain_mm']:.1f} mm rain in the last hour")
    return "\n".join(lines)


def build_messages(question, lang="en", record=None, history=()):
    if lang not in LANGUAGE_NAMES_EN:
        raise ValueError(f"Unsupported language {lang!r}")
    system = SYSTEM_RULES.format(language=LANGUAGE_NAMES_EN[lang], script_note=SCRIPT_NOTES[lang],
                                 grounding=GROUNDING[record is not None])
    if record:
        system += "\n\nDETECTION RESULT\n" + detection_context(record)
        system += "\n\nDISEASE INFORMATION\n" + disease_context(record["prediction"], lang)
        others = [t["class"] for t in record["top_k"][1:2] if t["probability"] >= 0.15]
        for c in others:  # the runner-up, when it is plausible, so the bot can discuss it
            system += "\n\nDISEASE INFORMATION (second possibility)\n" + disease_context(c, "en")
    msgs = [{"role": "system", "content": system}]
    msgs += [{"role": m["role"], "content": m["content"]} for m in list(history)[-MAX_HISTORY:]
             if m["role"] in ("user", "assistant")]
    msgs.append({"role": "user", "content": question[:MAX_QUESTION_CHARS]})
    return msgs


# ------------------------------------------------------------------ topic check
# Step 1 of every question: a one-word YES/NO decision "is this a farming question?". Off-topic
# questions get the fixed refusal (REFUSALS) without an answer call; farming questions go to the
# answer prompt, which then never refuses. Splitting the two jobs is far more reliable with an 8B
# model than asking it to judge and answer at once.
TOPIC_PROMPT = """You check whether a question to a farming assistant app is about farming.
Farming means: crops, fruits and vegetables, plant diseases and pests, soil, seeds, sowing, fertiliser and manure, irrigation, weather or seasons for farming, harvest and storage, livestock, dairy, cattle, goats, poultry and fish farming, farm tools and machines, selling produce and crop prices, and government schemes, loans, subsidies or insurance for farmers (for example PM-KISAN or crop insurance).
{context}A short follow-up that continues the farming conversation counts as farming.
General knowledge, sport, films, politics, celebrities, coding, homework and other topics are NOT farming.
Reply with exactly one word: YES if it is about farming, NO if it is not."""


GREETING = re.compile(
    r"^\s*(hi+|hello+|hey|namaste|namaskar|good (morning|afternoon|evening)|thanks?( you)?|thank u|ok(ay)?|"
    r"नमस्ते|नमस्कार|राम राम|धन्यवाद|शुक्रिया|आभार|ठीक है|हॅलो|हेलो)\W*$", re.IGNORECASE)


def is_greeting(question):
    """Greetings and thanks are always welcome (no topic check needed)."""
    return bool(GREETING.match(question or ""))


def build_topic_messages(question, has_result=False, history=(), result_label=None):
    context = ""
    if has_result:
        what = f" ({result_label})" if result_label else ""
        context = (f"The user is looking at a crop disease result{what} in the app. Any question about that leaf, "
                   "the disease or what to do is farming, for example: 'What should I do now?', 'Is it serious?', "
                   "'How do I cure it?', 'Will it spread?', 'Can I eat the fruit?'.\n")
    recent = [m for m in history if m["role"] in ("user", "assistant")][-2:]
    convo = "".join(f"{m['role'].upper()}: {m['content'][:300]}\n" for m in recent)
    user = (f"Earlier conversation:\n{convo}\n" if convo else "") + f"Question: {question[:MAX_QUESTION_CHARS]}"
    return [{"role": "system", "content": TOPIC_PROMPT.format(context=context)}, {"role": "user", "content": user}]


# ------------------------------------------------------------------ Ollama client
class OllamaChat:
    def __init__(self, url=DEFAULT_URL, model=DEFAULT_MODEL, session=None, timeout=(3, 180)):
        self.url, self.model = url.rstrip("/"), model
        self._http = session or requests.Session()
        self._timeout = timeout

    def status(self):
        """{"available": bool, "reason": str}"""
        try:
            r = self._http.get(f"{self.url}/api/tags", timeout=3)
            r.raise_for_status()
            names = [m.get("name", "") for m in r.json().get("models", [])]
        except (requests.RequestException, ValueError):
            return {"available": False, "reason": "The chat assistant (Ollama) is not running on this computer."}
        if not self._has_model(names):
            return {"available": False,
                    "reason": f"The chat model '{self.model}' is not downloaded. Run: ollama pull {self.model}"}
        return {"available": True, "reason": ""}

    def warm_up(self):
        """Ask Ollama to load the model into memory (no answer is generated). Loading takes
        10-40 s from disk; afterwards answers start in about a second."""
        try:
            self._http.post(f"{self.url}/api/generate", json={"model": self.model, "keep_alive": "15m"},
                            timeout=(3, 120))
        except requests.RequestException:
            pass

    def _has_model(self, names):
        """'llama3.1:8b' needs that exact tag; a name without a tag matches any tag of it."""
        m = self.model
        return any(n == m or (":" not in m and n.split(":")[0] == m) for n in names)

    def _payload(self, messages, stream):
        return {"model": self.model, "messages": messages, "stream": stream, "keep_alive": "15m",
                "options": {"temperature": 0.3, "num_ctx": 4096}}

    def reply(self, messages):
        try:
            r = self._http.post(f"{self.url}/api/chat", json=self._payload(messages, False), timeout=self._timeout)
        except requests.RequestException:
            raise ChatUnavailable("The chat assistant (Ollama) is not responding.") from None
        if r.status_code == 404:
            raise ChatUnavailable(f"The chat model '{self.model}' is not downloaded. Run: ollama pull {self.model}")
        if r.status_code != 200:
            raise ChatUnavailable(f"The chat assistant returned an error (HTTP {r.status_code}).")
        text = (r.json().get("message") or {}).get("content", "").strip()
        if not text:
            raise ChatUnavailable("The chat assistant returned an empty answer.")
        return text

    def is_farming(self, messages):
        """Run the topic check. Returns True/False, or None when the check could not run."""
        payload = {"model": self.model, "messages": messages, "stream": False, "keep_alive": "15m",
                   "options": {"temperature": 0, "num_predict": 3, "num_ctx": 4096}}
        try:
            r = self._http.post(f"{self.url}/api/chat", json=payload, timeout=self._timeout)
            if r.status_code != 200:
                return None
            word = (r.json().get("message") or {}).get("content", "").strip().upper()
        except (requests.RequestException, ValueError):
            return None
        if word.startswith("YES"):
            return True
        if word.startswith("NO"):
            return False
        return None

    def stream(self, messages):
        """Yield the answer in pieces as the model writes it."""
        try:
            r = self._http.post(f"{self.url}/api/chat", json=self._payload(messages, True),
                                timeout=self._timeout, stream=True)
        except requests.RequestException:
            raise ChatUnavailable("The chat assistant (Ollama) is not responding.") from None
        if r.status_code != 200:
            raise ChatUnavailable(f"The chat model '{self.model}' is not available (HTTP {r.status_code}).")
        got_text = False
        try:
            for line in r.iter_lines():
                if not line:
                    continue
                part = json.loads(line)
                if part.get("error"):
                    raise ChatUnavailable(f"The chat assistant failed: {part['error']}")
                piece = (part.get("message") or {}).get("content", "")
                if piece:
                    got_text = True
                    yield piece
                if part.get("done"):
                    break
        except requests.RequestException:
            raise ChatUnavailable("The connection to the chat assistant was lost.") from None
        finally:
            r.close()
        if not got_text:
            raise ChatUnavailable("The chat assistant returned an empty answer.")


# ------------------------------------------------------------------ fallback
FALLBACK_TEXT = {
    "en": {"intro": "The chat assistant is not available right now, so here is the saved information about this result.",
           "general": "The chat assistant is not available right now, so it cannot answer this question. Please "
                      "try again later. For a diagnosis, use the Detect page; disease information is on the Learn page.",
           "treatment": "Treatment", "prevention": "Prevention",
           "advice": "For pesticide doses, follow the product label and ask your local agriculture officer or KVK."},
    "hi": {"intro": "चैट सहायक अभी उपलब्ध नहीं है, इसलिए इस परिणाम की सहेजी गई जानकारी नीचे दी गई है।",
           "general": "चैट सहायक अभी उपलब्ध नहीं है, इसलिए इस प्रश्न का उत्तर नहीं दे सकता। कृपया बाद में फिर "
                      "प्रयास करें। रोग की जाँच के लिए Detect पेज और रोग की जानकारी के लिए Learn पेज देखें।",
           "treatment": "उपचार", "prevention": "रोकथाम",
           "advice": "कीटनाशक की मात्रा के लिए उत्पाद के लेबल का पालन करें और अपने स्थानीय कृषि अधिकारी या कृषि विज्ञान केंद्र (KVK) से पूछें।"},
    "mr": {"intro": "चॅट सहाय्यक सध्या उपलब्ध नाही, म्हणून या निकालाची जतन केलेली माहिती खाली दिली आहे.",
           "general": "चॅट सहाय्यक सध्या उपलब्ध नाही, त्यामुळे या प्रश्नाचे उत्तर देता येत नाही. कृपया नंतर पुन्हा "
                      "प्रयत्न करा. रोगाच्या तपासणीसाठी Detect पान आणि रोगाच्या माहितीसाठी Learn पान पाहा.",
           "treatment": "उपचार", "prevention": "प्रतिबंध",
           "advice": "कीटकनाशकाच्या मात्रेसाठी उत्पादनाच्या लेबलचे पालन करा आणि स्थानिक कृषी अधिकारी किंवा कृषी विज्ञान केंद्र (KVK) यांचा सल्ला घ्या."},
}


def fallback_answer(lang="en", record=None):
    """Pre-translated disease information (Markdown) for when the LLM is unavailable."""
    f = FALLBACK_TEXT.get(lang, FALLBACK_TEXT["en"])
    if not record:
        return f["general"]
    t = disease_text(record["prediction"], lang)
    out = [f["intro"], "", f"**{t['plant']}: {t['name']}**", "", t["description"], "", f"**{f['treatment']}**"]
    out += [f"- {x}" for x in t["treatment"]] + ["", f"**{f['prevention']}**"]
    out += [f"- {x}" for x in t["prevention"]] + ["", f"_{f['advice']}_"]
    return "\n".join(out)
