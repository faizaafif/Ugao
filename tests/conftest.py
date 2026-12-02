"""Test setup: every test run uses its own temporary data folder, never data/ugao.db."""
import os
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# must be set before backend modules are imported
os.environ["UGAO_DATA_DIR"] = tempfile.mkdtemp(prefix="ugao_test_")
os.environ["OPENWEATHER_API_KEY"] = ""      # no real weather calls in tests
os.environ["GEMINI_API_KEY"] = ""           # no real Gemini calls in tests (the local-model fakes are used)
os.environ["CHAT_PROVIDER"] = "auto"


@pytest.fixture(autouse=True)
def fake_model_and_no_weather(monkeypatch):
    """Every test uses the fake model and no weather unless it says otherwise."""
    from backend import detection
    from tests.fakes import FakePredictor
    monkeypatch.setattr(detection, "_predictor", FakePredictor())
    monkeypatch.setattr(detection, "get_weather_service", lambda: None)


@pytest.fixture(autouse=True)
def no_real_translator(monkeypatch):
    """The real translation model (2.5 GB) is never loaded in tests; tests that need translation use a fake."""
    from services import translate
    monkeypatch.setattr(translate, "available", lambda: False)


@pytest.fixture
def weather(monkeypatch):
    from backend import detection
    from tests.fakes import FakeWeather
    fw = FakeWeather()
    monkeypatch.setattr(detection, "get_weather_service", lambda: fw)
    return fw
