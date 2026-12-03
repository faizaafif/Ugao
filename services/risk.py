"""Rule-based disease risk score (synopsis formula). An advisory index, not a trained forecast.

    Risk = 100 x (0.45 x P + 0.25 x S + 0.30 x W)

P  disease probability = 1 - probability of the selected crop's healthy class
   (not the top-class confidence, so a confident "Healthy" result does not raise the risk).
S  severity factor = affected leaf area (%) / 50, at most 1. 0 when the classifier predicts a
   healthy leaf (the colour-based area on a healthy leaf is only measurement noise). When it
   predicts a disease, the area counts as at least MIN_DISEASED_PERCENT (2 %, the smallest "Mild"
   area in ml/severity.py), so S is never 0 for a diseased leaf: the colour rules can miss symptoms
   that are not brown or yellow (mosaic, mildew, leaf curl) or find no leaf at all.
W  weather factor (0-1) = mean of a humidity, a rainfall and a temperature factor:
     humidity     0 at <= 50 % relative humidity, rising linearly to 1 at >= 90 %
                  (90 % is the BLITECAST high-humidity threshold, Krause et al. 1975)
     rainfall     0 with no rain, rising linearly to 1 at >= 2.5 mm in the last hour
                  (2.5 mm/h is the usual boundary between light and moderate rain)
     temperature  1 inside the disease's favourable range (plant_info.DISEASE_WEATHER),
                  falling linearly to 0 at 8 deg C outside it
   For diseases favoured by dry weather (spider mites, whitefly-spread leaf curl virus) the
   humidity and rainfall factors are reversed (1 - factor). For diseases that weather hardly
   affects (mosaic virus) they are fixed at 0.5. For a healthy prediction, the widest favourable
   range of that crop's wet-weather diseases is used, with wet-weather factors.
Levels: Low 0-30, Medium 31-70, High 71-100 (applied to the score rounded half up to a whole number).
A confidently healthy leaf (P about 0.01) in very wet, mild weather scores about 30: a Low-level
warning, as the synopsis intends.
Without weather data the score uses P and S only, re-weighted to 0-100:
    100 x (0.45 x P + 0.25 x S) / 0.70, and is marked as "weather not included".
"""
from plant_info import DISEASE_WEATHER

W_P, W_S, W_W = 0.45, 0.25, 0.30
HUMIDITY_LOW, HUMIDITY_HIGH = 50.0, 90.0
RAIN_FULL_MM = 2.5
TEMP_FALLOFF = 8.0
MIN_DISEASED_PERCENT = 2.0   # floor for the affected area of a leaf predicted diseased
LEVELS = ((30, "Low"), (70, "Medium"), (100, "High"))


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def humidity_factor(rh):
    return clamp((rh - HUMIDITY_LOW) / (HUMIDITY_HIGH - HUMIDITY_LOW))


def rain_factor(mm_last_hour):
    return clamp((mm_last_hour or 0.0) / RAIN_FULL_MM)


def temperature_factor(temp_c, lo, hi, falloff=TEMP_FALLOFF):
    if lo <= temp_c <= hi:
        return 1.0
    gap = lo - temp_c if temp_c < lo else temp_c - hi
    return clamp(1.0 - gap / falloff)


def weather_profile(class_name):
    """Favourable temperature range and weather type for a predicted class."""
    if class_name in DISEASE_WEATHER:
        w = DISEASE_WEATHER[class_name]
        return w["temp"], w["favoured_by"]
    prefix = class_name.split("___")[0] + "___"
    ranges = [w["temp"] for c, w in DISEASE_WEATHER.items() if c.startswith(prefix) and w["favoured_by"] == "wet"]
    if not ranges:
        raise ValueError(f"No weather profile for {class_name!r}")
    return (min(r[0] for r in ranges), max(r[1] for r in ranges)), "wet"


def weather_factor(weather, class_name):
    """weather: dict with temp_c, humidity, rain_mm (last hour). Returns (W, details)."""
    (lo, hi), favoured_by = weather_profile(class_name)
    h = humidity_factor(weather["humidity"])
    r = rain_factor(weather.get("rain_mm", 0.0))
    t = temperature_factor(weather["temp_c"], lo, hi)
    if favoured_by == "dry":
        h, r = 1.0 - h, 1.0 - r
    elif favoured_by == "none":
        h = r = 0.5
    w = (h + r + t) / 3.0
    return w, {"humidity": h, "rain": r, "temperature": t, "temp_range": (lo, hi), "favoured_by": favoured_by}


def level_for(score):
    s = int(score + 0.5)  # round half up (Python's round() would turn 30.5 into 30)
    for limit, name in LEVELS:
        if s <= limit:
            return name
    return LEVELS[-1][1]


def risk_score(p_disease, severity_percent, class_name, is_healthy, weather=None):
    """Combine disease probability, severity and weather into a 0-100 score and a level."""
    p = clamp(p_disease)
    s = 0.0 if is_healthy else clamp(max(severity_percent, MIN_DISEASED_PERCENT) / 50.0)
    out = {"P": p, "S": s, "W": None, "weather_included": weather is not None, "weather_details": None}
    if weather is not None:
        w, details = weather_factor(weather, class_name)
        score = 100.0 * (W_P * p + W_S * s + W_W * w)
        out.update(W=w, weather_details=details,
                   contributions={"disease": 100 * W_P * p, "severity": 100 * W_S * s, "weather": 100 * W_W * w})
    else:
        score = 100.0 * (W_P * p + W_S * s) / (W_P + W_S)
        out["contributions"] = {"disease": 100 * W_P * p / (W_P + W_S), "severity": 100 * W_S * s / (W_P + W_S)}
    out["score"] = round(score, 1)
    out["level"] = level_for(score)
    return out
