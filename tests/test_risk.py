"""Fixed test cases for the risk score (services/risk.py). Run: python -m pytest"""
import pytest

from services.risk import (humidity_factor, level_for, rain_factor, risk_score, temperature_factor,
                           weather_factor, weather_profile)

WET_MILD = {"temp_c": 20, "humidity": 95, "rain_mm": 3.0}    # very wet, mild
COOL_WET = {"temp_c": 15, "humidity": 95, "rain_mm": 3.0}
HOT_DRY = {"temp_c": 35, "humidity": 30, "rain_mm": 0.0}
MITE_WEATHER = {"temp_c": 32, "humidity": 30, "rain_mm": 0.0}


# ---- factors
@pytest.mark.parametrize("rh, expected", [(30, 0), (50, 0), (70, 0.5), (90, 1), (100, 1)])
def test_humidity_factor(rh, expected):
    assert humidity_factor(rh) == pytest.approx(expected)


@pytest.mark.parametrize("mm, expected", [(None, 0), (0, 0), (1.25, 0.5), (2.5, 1), (10, 1)])
def test_rain_factor(mm, expected):
    assert rain_factor(mm) == pytest.approx(expected)


@pytest.mark.parametrize("t, expected", [(20, 1), (10, 1), (25, 1), (6, 0.5), (29, 0.5), (2, 0), (40, 0)])
def test_temperature_factor(t, expected):
    assert temperature_factor(t, 10, 25) == pytest.approx(expected)


def test_healthy_uses_widest_wet_range_of_crop():
    # tomato wet-weather diseases span 10-30 C; spider mites (dry, up to 35 C) are excluded
    assert weather_profile("Tomato___healthy") == ((10, 30), "wet")
    assert weather_profile("Potato___healthy") == ((10, 30), "wet")


def test_dry_favoured_disease_reverses_humidity_and_rain():
    w_dry, d = weather_factor(MITE_WEATHER, "Tomato___Spider_mites Two-spotted_spider_mite")
    assert d["favoured_by"] == "dry" and w_dry == pytest.approx(1.0)
    w_wet, _ = weather_factor(WET_MILD | {"temp_c": 30}, "Tomato___Spider_mites Two-spotted_spider_mite")
    assert w_wet == pytest.approx(1 / 3)


def test_weather_neutral_disease():
    w, d = weather_factor(HOT_DRY | {"temp_c": 25}, "Tomato___Tomato_mosaic_virus")
    assert (d["humidity"], d["rain"]) == (0.5, 0.5) and w == pytest.approx(2 / 3)


# ---- levels
@pytest.mark.parametrize("score, level", [(0, "Low"), (30, "Low"), (30.49, "Low"), (30.5, "Medium"),
                                          (70, "Medium"), (70.49, "Medium"), (70.5, "High"), (100, "High")])
def test_levels(score, level):
    assert level_for(score) == level


# ---- whole score: fixed cases
def test_healthy_leaf_in_very_wet_weather_is_about_30_low():
    r = risk_score(p_disease=0.01, severity_percent=1.5, class_name="Tomato___healthy", is_healthy=True,
                   weather=WET_MILD)
    assert r["S"] == 0                      # severity noise on a healthy leaf is ignored
    assert r["score"] == pytest.approx(30.45, abs=0.06)  # stored to one decimal place
    assert r["level"] == "Low"


def test_healthy_leaf_in_dry_weather_is_near_zero():
    r = risk_score(0.01, 0.0, "Potato___healthy", True, HOT_DRY)
    assert r["score"] < 5 and r["level"] == "Low"


def test_severe_late_blight_in_cool_wet_weather_is_high():
    r = risk_score(0.97, 30.0, "Potato___Late_blight", False, COOL_WET)
    assert r["W"] == pytest.approx(1.0)
    assert r["score"] == pytest.approx(100 * (0.45 * 0.97 + 0.25 * 0.6 + 0.30 * 1.0), abs=0.05)
    assert r["level"] == "High"


def test_same_late_blight_in_hot_dry_weather_drops_to_medium():
    r = risk_score(0.97, 30.0, "Potato___Late_blight", False, HOT_DRY)
    assert r["W"] == pytest.approx(0.0)
    assert r["level"] == "Medium"


def test_spider_mites_hot_dry_high_and_wet_medium():
    mites = "Tomato___Spider_mites Two-spotted_spider_mite"
    assert risk_score(0.9, 10.0, mites, False, MITE_WEATHER)["level"] == "High"
    assert risk_score(0.9, 10.0, mites, False, WET_MILD | {"temp_c": 30})["level"] == "Medium"


def test_severity_factor_is_capped_at_one():
    assert risk_score(1.0, 80.0, "Tomato___Late_blight", False, COOL_WET)["S"] == 1.0
    assert risk_score(1.0, 80.0, "Tomato___Late_blight", False, COOL_WET)["score"] == pytest.approx(100.0)


@pytest.mark.parametrize("percent, expected_s", [(0.0, 0.04), (0.5, 0.04), (2.0, 0.04), (5.0, 0.1)])
def test_diseased_leaf_has_minimum_severity(percent, expected_s):
    # colour rules found little or no affected area, but the classifier found a disease
    r = risk_score(0.98, percent, "Tomato___Tomato_mosaic_virus", False, HOT_DRY)
    assert r["S"] == pytest.approx(expected_s)
    assert r["contributions"]["severity"] == pytest.approx(25 * expected_s)


def test_without_weather_uses_p_and_s_only():
    r = risk_score(0.97, 30.0, "Potato___Late_blight", False, weather=None)
    assert r["weather_included"] is False and r["W"] is None
    assert r["score"] == pytest.approx(100 * (0.45 * 0.97 + 0.25 * 0.6) / 0.70, abs=0.05)
    assert r["level"] == "High"


def test_contributions_add_up_to_score():
    r = risk_score(0.6, 12.0, "Corn_(maize)___Common_rust_", False, WET_MILD)
    assert sum(r["contributions"].values()) == pytest.approx(r["score"], abs=0.05)


def test_every_disease_class_has_a_profile():
    from ml.data import load_classes
    for c in load_classes():
        (lo, hi), kind = weather_profile(c)
        assert lo < hi and kind in ("wet", "dry", "none")
