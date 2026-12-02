"""Machine translation for the chat's translate - answer - translate pipeline.

Llama 3.1 8B does not officially support Marathi, so for Marathi the farmer's question is translated
to English, the model answers in English (its strongest language, grounded in the English disease
information) and the answer is translated back. Translator: NLLB-200 distilled 600M (Meta, 2022),
run on the CPU so it does not compete with Ollama for GPU memory.

Optional: needs `pip install transformers sentencepiece`; the model (about 2.5 GB) downloads from
Hugging Face on first use. Without it, `available()` is False and the chat answers in Marathi
directly, as before.
"""
import functools
import importlib.util
import re
import threading

MODEL_NAME = "facebook/nllb-200-distilled-600M"
CODES = {"en": "eng_Latn", "hi": "hin_Deva", "mr": "mar_Deva"}
MAX_CHUNK_CHARS = 300          # NLLB works best on sentence-sized input
NUM_BEAMS = 1                  # greedy: as good as 2 beams here and about 30 % faster
THREADS = 4                    # CPU threads for translation; leaves the rest for Ollama (measured faster than 10)

# Farming glossary. NLLB is a general translator and gets farming words wrong (measured:
# कांदा -> "peanut", शेणखत -> "throw", करपा left as "karpa"). Before translating, these terms are
# replaced with the right word in the target language; NLLB keeps such words unchanged.
# Marathi -> English: stems, so that inflected forms (कांद्याची, बटाट्यावर) are covered too.
GLOSSARY_MR_EN = {
    "उशिरा येणारा करपा": "late blight", "लवकर येणारा करपा": "early blight", "करपा": "blight",
    "तांबेरा": "rust", "भुरी": "powdery mildew", "केवडा": "downy mildew", "मर रोग": "wilt",
    "बुरशीनाशक": "fungicide", "कीटकनाशक": "insecticide", "तणनाशक": "herbicide", "बुरशी": "fungus",
    "शेणखत": "cow dung manure", "गांडूळ खत": "vermicompost", "सेंद्रिय खत": "organic manure",
    "रासायनिक खत": "chemical fertiliser", "युरिया": "urea", "पांढरी माशी": "whitefly", "मावा": "aphids",
    "फवारणी": "spraying", "पेरणी": "sowing", "लागवड": "planting", "काढणी": "harvesting",
    "ठिबक सिंचन": "drip irrigation", "ठिबक": "drip irrigation", "तुषार सिंचन": "sprinkler irrigation",
    "खरीप": "kharif", "रब्बी": "rabi",
    "टोमॅटो": "tomato", "बटाटा": "potato", "बटाट्या": "potato", "मका": "maize", "मक्या": "maize",
    "सफरचंद": "apple", "कांदा": "onion", "कांद्या": "onion", "लसूण": "garlic", "मिरची": "chilli",
    "वांगी": "brinjal", "वांग्या": "brinjal", "कापूस": "cotton", "कापसा": "cotton", "सोयाबीन": "soybean",
    "गहू": "wheat", "गव्हा": "wheat", "ज्वारी": "sorghum", "बाजरी": "pearl millet", "हरभरा": "chickpea",
    "हरभऱ्या": "chickpea", "द्राक्ष": "grape", "डाळिंब": "pomegranate", "केळी": "banana", "उसा": "sugarcane",
}
# English -> Marathi: whole words, any letter case.
GLOSSARY_EN_MR = {
    "late blight": "उशिरा येणारा करपा", "early blight": "लवकर येणारा करपा", "blight": "करपा",
    "powdery mildew": "भुरी", "downy mildew": "केवडा", "fungicides": "बुरशीनाशके", "fungicide": "बुरशीनाशक",
    "insecticides": "कीटकनाशके", "insecticide": "कीटकनाशक", "pesticides": "कीटकनाशके", "pesticide": "कीटकनाशक",
    "cow dung manure": "शेणखत", "farmyard manure": "शेणखत", "cow manure": "शेणखत", "cow dung": "शेण",
    "FYM": "शेणखत", "manure": "खत", "vermicompost": "गांडूळ खत",
    "whiteflies": "पांढरी माशी", "whitefly": "पांढरी माशी", "aphids": "मावा",
    "Krishi Vigyan Kendra": "कृषी विज्ञान केंद्र",
}
GLOSSARIES = {("mr", "en"): GLOSSARY_MR_EN, ("en", "mr"): GLOSSARY_EN_MR}

_lock = threading.Lock()
_state = {"model": None, "tokenizer": None, "error": None}

# Markdown kept around each line: heading marks, bullets and numbers.
_PREFIX = re.compile(r"^(\s*(?:#{1,6}\s+|[-*•]\s+|\d+[.)]\s+)?)(.*)$")
_HAS_WORDS = re.compile(r"[A-Za-zऀ-ॿ]")
_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")


class TranslatorUnavailable(Exception):
    """The translation model is not installed or could not be loaded."""


def installed():
    return all(importlib.util.find_spec(m) is not None for m in ("transformers", "sentencepiece", "torch"))


def available():
    """True when the packages are installed and loading has not already failed."""
    return installed() and _state["error"] is None


def _load():
    if _state["model"] is not None:
        return _state["tokenizer"], _state["model"]
    with _lock:
        if _state["model"] is None:
            if _state["error"] is not None:
                raise TranslatorUnavailable(_state["error"])
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                tok = AutoTokenizer.from_pretrained(MODEL_NAME)
                model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).eval()
            except Exception as e:                      # missing package, no internet on first use, ...
                _state["error"] = f"Translator could not be loaded: {e}"
                raise TranslatorUnavailable(_state["error"]) from None
            _state["tokenizer"], _state["model"] = tok, model
    return _state["tokenizer"], _state["model"]


def warm_up():
    """Load the model in advance (the first load takes 10-30 s, plus the download the first time)."""
    try:
        _load()
    except TranslatorUnavailable:
        pass


@functools.lru_cache(maxsize=4096)
def _translate_chunk(text, src, tgt):
    import torch
    tok, model = _load()
    tok.src_lang = CODES[src]
    enc = tok(text, return_tensors="pt", truncation=True, max_length=256)
    before = torch.get_num_threads()
    torch.set_num_threads(min(THREADS, before))
    try:
        with torch.inference_mode():
            out = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(CODES[tgt]),
                                 num_beams=NUM_BEAMS, no_repeat_ngram_size=4,
                                 max_new_tokens=int(enc["input_ids"].shape[1] * 2.5) + 20)
    finally:
        torch.set_num_threads(before)
    return tok.decode(out[0], skip_special_tokens=True).strip()


@functools.lru_cache(maxsize=None)
def _glossary_pattern(src, tgt):
    terms = sorted(GLOSSARIES[(src, tgt)], key=len, reverse=True)       # longest first
    if src == "en":
        return re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")\b", re.IGNORECASE)
    # Marathi: the term must start a word; suffixes may follow (कांद्याची, बटाट्यावर)
    return re.compile(r"(?<![ऀ-ॿ])(" + "|".join(map(re.escape, terms)) + r")")


def apply_glossary(text, src, tgt):
    """Replace farming terms with their translation before machine translation."""
    glossary = GLOSSARIES.get((src, tgt))
    if not glossary:
        return text
    lookup = {k.lower(): v for k, v in glossary.items()}
    pad = " " if src != "en" else ""          # an English word inside Marathi needs space from the suffix
    out = _glossary_pattern(src, tgt).sub(lambda m: pad + lookup[m.group(1).lower()] + pad, text)
    return re.sub(r" {2,}", " ", out).strip()


def _chunks(text):
    """Split a line into sentence groups of at most MAX_CHUNK_CHARS."""
    out, cur = [], ""
    for s in _SENTENCE_END.split(text):
        if cur and len(cur) + 1 + len(s) > MAX_CHUNK_CHARS:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur:
        out.append(cur)
    return out


def translate_line(line, src, tgt):
    """Translate one line of Markdown, keeping its bullet or heading mark and a whole-line bold."""
    if src == tgt or not line.strip():
        return line
    prefix, body = _PREFIX.match(line).groups()
    bold = len(body) > 4 and body.startswith("**") and body.endswith("**")
    body = body.replace("**", "").strip()
    if not _HAS_WORDS.search(body):
        return line
    body = apply_glossary(body, src, tgt)
    out = " ".join(_translate_chunk(c, src, tgt) for c in _chunks(body))
    return prefix + (f"**{out}**" if bold else out)


def translate(text, src, tgt):
    """Translate text line by line (Markdown structure kept). Raises TranslatorUnavailable."""
    if src == tgt:
        return text
    return "\n".join(translate_line(line, src, tgt) for line in text.split("\n"))
