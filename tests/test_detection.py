"""Detection pipeline, storage, history, farms, weather and dashboard (the backend the app uses).
Most tests use a fake model and fake weather; one uses the real model.
Run: python -m pytest tests/test_detection.py
"""
import io
import os

import pytest
from PIL import Image

from backend import config, db, detection, storage
from backend.detection import InvalidInput
from plant_info_i18n import disease_text
from tests.fakes import detect, image_bytes, new_user

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_LEAF = os.path.join(ROOT, "original_dataset", "plantvillage dataset", "color", "Tomato___Late_blight",
                         "0003faa8-4b27-4c65-bf42-6d9e352ca1a5___RS_Late.B 4946.JPG")


@pytest.fixture
def user():
    return new_user()


def status_of(fn, *a, **kw):
    with pytest.raises(InvalidInput) as e:
        fn(*a, **kw)
    return e.value.status, str(e.value)


def test_uses_temporary_database():
    assert config.db_path().startswith(os.environ["UGAO_DATA_DIR"])


@pytest.mark.parametrize("lang, sample", [("en", "Late Blight"), ("hi", "पछेती झुलसा"), ("mr", "उशिरा येणारा करपा")])
def test_disease_information_in_each_language(lang, sample):
    t = disease_text("Tomato___Late_blight", lang)
    assert sample in t["name"] and t["treatment"] and t["prevention"]


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize("crop", ["Grape", "tomato", ""])
def test_rejects_unsupported_crop(user, crop):
    status, msg = status_of(detect, user, crop=crop)
    assert status == 400 and "Unsupported crop" in msg


def test_rejects_wrong_file_type(user):
    assert status_of(detect, user, data=b"hello", ctype="text/plain")[0] == 415


def test_rejects_gif_even_with_image_content_type(user):
    assert status_of(detect, user, data=image_bytes("GIF"), ctype="image/jpeg")[0] == 415


def test_rejects_corrupt_image(user):
    status, msg = status_of(detect, user, data=image_bytes()[:200])
    assert status == 400 and "readable image" in msg


def test_rejects_empty_file(user):
    assert status_of(detect, user, data=b"")[0] == 400


def test_rejects_file_over_10_mb(user):
    assert status_of(detect, user, data=b"\xff\xd8" + b"0" * (config.MAX_UPLOAD_BYTES + 10))[0] == 413


@pytest.mark.parametrize("fmt, ctype", [("PNG", "image/png"), ("WEBP", "image/webp")])
def test_accepts_png_and_webp(user, fmt, ctype):
    assert detect(user, data=image_bytes(fmt), ctype=ctype)["prediction"]


# ------------------------------------------------------------------ detect, store, history
def test_detect_stores_record_and_images(user):
    rec = detect(user)
    assert rec["prediction"] == "Tomato___Late_blight" and rec["condition"] == "Late Blight"
    assert rec["risk"]["weather_included"] is False and rec["weather_error"]
    for rel in rec["images"].values():
        with Image.open(storage.path_of(rel)) as im:
            assert im.format == "JPEG"
    stored = db.get_detection(user["id"], rec["id"])
    assert stored["risk"] == rec["risk"] and stored["severity"] == rec["severity"]


def test_stored_photo_has_no_exif(user):
    buf = io.BytesIO()
    img = Image.new("RGB", (200, 200), (50, 120, 50))
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"          # camera make
    img.save(buf, format="JPEG", exif=exif)
    rec = detect(user, data=buf.getvalue())
    with Image.open(storage.path_of(rec["images"]["photo"])) as saved:
        assert not saved.getexif()


def test_history_list_filter_and_delete(user):
    a = detect(user, crop="Potato")
    b = detect(user, crop="Apple")
    _, items = db.list_detections(user["id"], crop="Potato")
    assert a["id"] in [x["id"] for x in items] and b["id"] not in [x["id"] for x in items]
    assert db.list_detections(user["id"], limit=1)[1][0]["id"] == b["id"]          # newest first
    photo = storage.path_of(a["images"]["photo"])
    assert os.path.exists(photo)
    assert detection.delete_detection(user["id"], a["id"]) is True
    assert db.get_detection(user["id"], a["id"]) is None and not os.path.exists(photo)
    assert detection.delete_detection(user["id"], a["id"]) is False


@pytest.mark.parametrize("rel", ["../ugao.db", "detections/../../ugao.db", "../../backend/db.py"])
def test_media_paths_cannot_leave_the_media_folder(rel):
    with pytest.raises(ValueError):
        storage.path_of(rel)


# ------------------------------------------------------------------ farms, crops, weather
def test_farm_and_crops(user):
    farm = detection.create_farm(user["id"], "North field", "Nashik, IN")
    assert farm["id"] and farm["lat"] is None                      # no weather key -> not geocoded
    crop = db.create_crop(user["id"], farm["id"], "Tomato", planted_on="2026-10-01")
    assert [c["crop"] for c in db.list_crops(user["id"], farm["id"])] == ["Tomato"] and crop["id"]
    assert db.update_farm(user["id"], farm["id"], name="South field")["name"] == "South field"
    assert status_of(detection.create_farm, user["id"], "", "x")[0] == 400
    assert db.delete_farm(user["id"], farm["id"]) is True
    assert db.get_farm(user["id"], farm["id"]) is None and db.list_crops(user["id"], farm["id"]) == []


def test_farm_is_geocoded_and_its_location_used_for_weather(user, weather):
    farm = detection.create_farm(user["id"], "Vineyard road", "Nashik, IN")
    assert (farm["lat"], farm["lon"]) == (19.99, 73.79)
    crop = db.create_crop(user["id"], farm["id"], "Tomato")
    rec = detect(user, crop_id=crop["id"])
    assert rec["farm_id"] == farm["id"] and rec["crop_id"] == crop["id"]
    assert weather.calls[-1] == (19.99, 73.79)
    assert rec["risk"]["weather_included"] is True and rec["risk"]["level"] == "High"


def test_unknown_farm_location_is_rejected(user, weather):
    assert status_of(detection.create_farm, user["id"], "X", "Nowhere, XX")[0] == 400


def test_crop_record_must_match_crop_and_farm(user):
    f1 = detection.create_farm(user["id"], "A", "Pune, IN")
    f2 = detection.create_farm(user["id"], "B", "Pune, IN")
    c1 = db.create_crop(user["id"], f1["id"], "Tomato")
    assert status_of(detect, user, crop="Potato", crop_id=c1["id"])[0] == 400
    assert status_of(detect, user, crop="Tomato", crop_id=c1["id"], farm_id=f2["id"])[0] == 400
    assert status_of(detect, user, farm_id=999999)[0] == 404


def test_deleting_farm_keeps_its_detections(user):
    farm = detection.create_farm(user["id"], "Temp", "Pune, IN")
    rec = detect(user, farm_id=farm["id"])
    db.delete_farm(user["id"], farm["id"])
    kept = db.get_detection(user["id"], rec["id"])
    assert kept["id"] == rec["id"] and kept["farm_id"] is None


def test_weather_lookup(weather):
    w, place, err = detection.weather_for("Pune, IN")
    assert w["humidity"] == 95.0 and place["name"] == "Pune" and err is None
    w, place, err = detection.weather_for("Nowhere, XX")
    assert w is None and "not found" in err


def test_weather_unavailable_without_key():
    w, place, err = detection.weather_for("Pune, IN")
    assert w is None and "API key" in err


def test_unknown_location_does_not_block_detection(user, weather):
    rec = detect(user, location="Nowhere, XX")
    assert rec["prediction"] and rec["risk"]["weather_included"] is False and "not found" in rec["weather_error"]


def test_dashboard(user):
    farm = detection.create_farm(user["id"], "Dash", "Pune, IN")
    detect(user, crop="Tomato", farm_id=farm["id"])
    detect(user, crop="Tomato", farm_id=farm["id"])
    detect(user, crop="Apple", farm_id=farm["id"])
    d = db.dashboard(user["id"], farm["id"])
    assert d["total"] == 3 and d["healthy"] == 1 and d["diseased"] == 2
    assert d["top_conditions"][0] == {"prediction": "Tomato___Late_blight", "count": 2}
    assert sum(d["risk_levels"].values()) == 3 and len(d["trend"]) == 1 and d["trend"][0]["detections"] == 3
    assert db.dashboard(user["id"], crop="Apple")["total"] == 1


# ------------------------------------------------------------------ real model, end to end
@pytest.mark.skipif(not os.path.exists(REAL_LEAF), reason="PlantVillage images not available")
def test_real_model_end_to_end(monkeypatch, user):
    monkeypatch.setattr(detection, "_predictor", None)          # load the real model
    with open(REAL_LEAF, "rb") as fh:
        rec = detect(user, data=fh.read())
    assert rec["prediction"] == "Tomato___Late_blight" and rec["confidence"] > 0.8
    assert rec["severity"]["leaf_found"] and rec["risk"]["level"] in ("Medium", "High")
    assert os.path.exists(storage.path_of(rec["images"]["heatmap"]))
