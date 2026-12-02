"""Current weather from OpenWeatherMap (free tier), cached for 30 minutes per location.

    from services.weather import WeatherService
    ws = WeatherService(api_key)
    place = ws.geocode("Pune, IN")          # -> {"name", "lat", "lon", "country"}
    now = ws.current(place["lat"], place["lon"])
    # -> {"temp_c", "humidity", "rain_mm", "description", "location", "fetched_at", "from_cache"}

The API key comes from the caller (the app reads it from .streamlit/secrets.toml or the
OPENWEATHER_API_KEY environment variable); it is never written to logs or results.
"""
import os
import threading
import time

import requests

CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
GEOCODE_URL = "https://api.openweathermap.org/geo/1.0/direct"
CACHE_SECONDS = 30 * 60
TIMEOUT = 8


class WeatherError(Exception):
    """A user-facing reason why weather is not available."""


def api_key_from_env():
    return os.environ.get("OPENWEATHER_API_KEY") or None


class WeatherService:
    def __init__(self, api_key, cache_seconds=CACHE_SECONDS, session=None, clock=time.time):
        if not api_key:
            raise WeatherError("No OpenWeatherMap API key is configured.")
        self._key = api_key
        self._ttl = cache_seconds
        self._http = session or requests.Session()
        self._clock = clock
        self._lock = threading.Lock()
        self._weather_cache = {}   # (lat, lon) rounded to ~1 km -> (time, result)
        self._geo_cache = {}       # query -> place

    def _get(self, url, params):
        try:
            resp = self._http.get(url, params={**params, "appid": self._key}, timeout=TIMEOUT)
        except requests.RequestException:
            raise WeatherError("Could not reach the weather service. Check the internet connection.") from None
        if resp.status_code == 401:
            raise WeatherError("The OpenWeatherMap API key was rejected. New keys can take up to "
                               "2 hours to activate; otherwise check the key.")
        if resp.status_code == 429:
            raise WeatherError("The weather service limit was reached. Try again in a few minutes.")
        if resp.status_code != 200:
            raise WeatherError(f"The weather service returned an error (HTTP {resp.status_code}).")
        return resp.json()

    def geocode(self, query):
        query = " ".join(query.split())
        if not query:
            raise WeatherError("Enter a farm location (for example: Pune, IN).")
        with self._lock:
            if query.lower() in self._geo_cache:
                return self._geo_cache[query.lower()]
        data = self._get(GEOCODE_URL, {"q": query, "limit": 1})
        if not data:
            raise WeatherError(f"Location '{query}' was not found. Try 'City, country code', e.g. 'Nashik, IN'.")
        place = {"name": data[0].get("name", query), "country": data[0].get("country", ""),
                 "lat": float(data[0]["lat"]), "lon": float(data[0]["lon"])}
        with self._lock:
            self._geo_cache[query.lower()] = place
        return place

    def current(self, lat, lon):
        key = (round(lat, 2), round(lon, 2))
        now = self._clock()
        with self._lock:
            hit = self._weather_cache.get(key)
            if hit and now - hit[0] < self._ttl:
                return {**hit[1], "from_cache": True}
        data = self._get(CURRENT_URL, {"lat": lat, "lon": lon, "units": "metric"})
        try:
            rain = data.get("rain") or {}
            result = {
                "temp_c": float(data["main"]["temp"]),
                "humidity": float(data["main"]["humidity"]),
                # mm in the last hour; fall back to a 3-hour total spread over 3 hours
                "rain_mm": float(rain.get("1h", rain.get("3h", 0.0) / 3.0)),
                "description": (data.get("weather") or [{}])[0].get("description", ""),
                "location": data.get("name", ""),
                "fetched_at": now,
            }
        except (KeyError, TypeError, ValueError):
            raise WeatherError("The weather service sent an unexpected response.") from None
        with self._lock:
            self._weather_cache[key] = (now, result)
        return {**result, "from_cache": False}
