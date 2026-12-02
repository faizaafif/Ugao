"""Weather service tests with a fake HTTP session (no network, no API key needed)."""
import pytest
import requests

from services.weather import CURRENT_URL, GEOCODE_URL, WeatherError, WeatherService


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = responses   # url -> FakeResponse or exception
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        r = self.responses[url]
        if isinstance(r, Exception):
            raise r
        return r


WEATHER_OK = {"main": {"temp": 24.6, "humidity": 81}, "rain": {"1h": 0.8},
              "weather": [{"description": "light rain"}], "name": "Pune"}


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def service(responses, clock=None):
    return WeatherService("test-key", session=FakeSession(responses), clock=clock or Clock())


def test_needs_api_key():
    with pytest.raises(WeatherError):
        WeatherService("")


def test_parses_current_weather_and_sends_key():
    ws = service({CURRENT_URL: FakeResponse(200, WEATHER_OK)})
    w = ws.current(18.52, 73.86)
    assert (w["temp_c"], w["humidity"], w["rain_mm"], w["location"]) == (24.6, 81.0, 0.8, "Pune")
    url, params = ws._http.calls[0]
    assert params["appid"] == "test-key" and params["units"] == "metric"


def test_rain_fallbacks():
    three_hour = WEATHER_OK | {"rain": {"3h": 3.0}}
    assert service({CURRENT_URL: FakeResponse(200, three_hour)}).current(1, 1)["rain_mm"] == pytest.approx(1.0)
    no_rain = {k: v for k, v in WEATHER_OK.items() if k != "rain"}
    assert service({CURRENT_URL: FakeResponse(200, no_rain)}).current(1, 1)["rain_mm"] == 0.0


def test_cache_for_30_minutes():
    clock = Clock()
    ws = service({CURRENT_URL: FakeResponse(200, WEATHER_OK)}, clock)
    assert ws.current(18.5204, 73.8567)["from_cache"] is False
    clock.t += 29 * 60
    assert ws.current(18.5201, 73.8569)["from_cache"] is True     # same place (rounded to ~1 km)
    assert len(ws._http.calls) == 1
    clock.t += 2 * 60                                              # 31 minutes after the first call
    assert ws.current(18.5204, 73.8567)["from_cache"] is False
    assert len(ws._http.calls) == 2


def test_rejected_key_gives_clear_message():
    with pytest.raises(WeatherError, match="rejected"):
        service({CURRENT_URL: FakeResponse(401, {})}).current(1, 1)


def test_network_failure_gives_clear_message():
    with pytest.raises(WeatherError, match="reach"):
        service({CURRENT_URL: requests.ConnectionError("down")}).current(1, 1)


def test_unexpected_response():
    with pytest.raises(WeatherError, match="unexpected"):
        service({CURRENT_URL: FakeResponse(200, {"main": {}})}).current(1, 1)


def test_geocode_and_cache():
    ws = service({GEOCODE_URL: FakeResponse(200, [{"name": "Pune", "country": "IN", "lat": 18.52, "lon": 73.86}])})
    assert ws.geocode("Pune,  IN") == {"name": "Pune", "country": "IN", "lat": 18.52, "lon": 73.86}
    ws.geocode("pune, in")
    assert len(ws._http.calls) == 1


def test_geocode_not_found_and_empty():
    ws = service({GEOCODE_URL: FakeResponse(200, [])})
    with pytest.raises(WeatherError, match="not found"):
        ws.geocode("Atlantis")
    with pytest.raises(WeatherError, match="Enter"):
        ws.geocode("   ")
