"""Settings. Data stays local: an SQLite file and a media folder under data/.

Environment variables (all optional):
    UGAO_DATA_DIR         where ugao.db and media/ live (default: <project>/data)
    OPENWEATHER_API_KEY   OpenWeatherMap key (otherwise read from .streamlit/secrets.toml)
    FARM_LOCATION         default weather location (otherwise secrets.toml, else "Pune, IN")
    GEMINI_API_KEY        Google Gemini key for the chat (otherwise the local Ollama model is used)
    GEMINI_MODEL          Gemini model (default gemini-3.5-flash-lite)
    CHAT_PROVIDER         auto (Gemini if a key is set, else Ollama) | gemini | ollama
"""
import os
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECRETS_FILE = os.path.join(ROOT, ".streamlit", "secrets.toml")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
ALLOWED_FORMATS = set(ALLOWED_TYPES.values())


def data_dir():
    return os.environ.get("UGAO_DATA_DIR") or os.path.join(ROOT, "data")


def db_path():
    return os.path.join(data_dir(), "ugao.db")


def media_dir():
    return os.path.join(data_dir(), "media")


def _secrets():
    try:
        with open(SECRETS_FILE, "rb") as fh:
            return tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def setting(name, default=None):
    """Environment first (an empty value means 'off'), then secrets.toml, then the default."""
    if name in os.environ:
        return os.environ[name] or default
    return _secrets().get(name) or default


def openweather_key():
    key = (setting("OPENWEATHER_API_KEY") or "").strip()
    return None if not key or key.startswith("paste-") else key


def gemini_key():
    key = (setting("GEMINI_API_KEY") or "").strip()
    return None if not key or key.startswith("paste-") else key


def default_location():
    return setting("FARM_LOCATION", "Pune, IN")
