"""The detection pipeline used by the Streamlit app.

    image bytes + crop (+ farm or location)
      -> validate -> EfficientNet-B4 (crop-restricted) + unclear check + Grad-CAM + severity
      -> weather for the farm location (30-minute cache) -> risk score
      -> save photo, heatmap and severity overlay; save the record in SQLite -> record

Record fields:
    id, created_at, farm_id, crop_id, crop, prediction, condition, plant, confidence, p_disease,
    is_healthy, unclear, unclear_reasons, top_k [{class, probability}],
    severity {percent, label, factor, leaf_found, leaf_coverage},
    weather {temp_c, humidity, rain_mm, description, location, fetched_at} | null,
    place {name, country, lat, lon} | null, weather_error | null,
    risk {score, level, P, S, W, weather_included, contributions, weather_details},
    images {photo, heatmap, severity}  (paths relative to data/media/)
"""
import io
import threading

from PIL import Image, UnidentifiedImageError

from backend import config, db, storage
from ml.classes import CROPS
from plant_info import DISEASES
from services.risk import risk_score
from services.weather import WeatherError, WeatherService


class InvalidInput(ValueError):
    """A problem with the request that the user can fix (shown as a 400/413/415 error)."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------ shared singletons
_lock = threading.Lock()
_predict_lock = threading.Lock()
_predictor = None
_weather = {"key": None, "service": None}


def get_predictor():
    """The app's model (ml.predict.DEFAULT_CHECKPOINT), loaded once per process."""
    global _predictor
    with _lock:
        if _predictor is None:
            from ml.predict import Predictor
            _predictor = Predictor()
        return _predictor


def get_weather_service():
    """WeatherService for the configured key, or None when no key is set."""
    key = config.openweather_key()
    with _lock:
        if key != _weather["key"]:
            _weather.update(key=key, service=WeatherService(key) if key else None)
        return _weather["service"]


# ------------------------------------------------------------------ validation
def validate_crop(crop):
    if crop not in CROPS:
        raise InvalidInput(f"Unsupported crop '{crop}'. Choose one of: {', '.join(CROPS)}.")
    return crop


def load_image(data: bytes, content_type=None) -> Image.Image:
    if not data:
        raise InvalidInput("The uploaded file is empty.")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise InvalidInput("The image is larger than 10 MB.", status=413)
    if content_type and content_type not in config.ALLOWED_TYPES:
        raise InvalidInput("Only JPEG, PNG and WEBP images are accepted.", status=415)
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.verify()                                   # structure check
        img = Image.open(io.BytesIO(data))
        img.load()                                     # full decode
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise InvalidInput("The file is not a readable image.") from None
    if fmt not in config.ALLOWED_FORMATS:
        raise InvalidInput("Only JPEG, PNG and WEBP images are accepted.", status=415)
    return img.convert("RGB")


# ------------------------------------------------------------------ weather + risk
def weather_for(location=None, lat=None, lon=None):
    """(weather, place, error). Never raises: a weather problem must not block a diagnosis."""
    ws = get_weather_service()
    if ws is None:
        return None, None, "Weather is not set up yet (no OpenWeatherMap API key)."
    try:
        if lat is None or lon is None:
            place = ws.geocode(location or config.default_location())
        else:
            place = {"name": location or "", "country": "", "lat": lat, "lon": lon}
        return ws.current(place["lat"], place["lon"]), place, None
    except WeatherError as e:
        return None, None, str(e)


def locate(location, lat=None, lon=None):
    """Coordinates for a farm location. Uses the given lat/lon if both are set; otherwise looks the
    name up when a weather key is configured (returns (None, None) without a key). Raises
    InvalidInput when the place cannot be found."""
    if lat is not None and lon is not None:
        return lat, lon
    ws = get_weather_service()
    if ws is None:
        return None, None
    try:
        place = ws.geocode(location)
    except WeatherError as e:
        raise InvalidInput(str(e)) from None
    return place["lat"], place["lon"]


def create_farm(user_id, name, location, lat=None, lon=None):
    if user_id is None:
        raise InvalidInput("Log in to save farms.", status=401)
    name, location = (name or "").strip(), (location or "").strip()
    if not name or not location:
        raise InvalidInput("Enter a farm name and a location.")
    lat, lon = locate(location, lat, lon)
    return db.create_farm(user_id, name[:100], location[:200], lat, lon)


# ------------------------------------------------------------------ pipeline
def run_detection(data: bytes, crop, content_type=None, farm_id=None, crop_id=None, location=None, user_id=None):
    """Analyse one leaf photo. With a user_id the result is saved to that user's history (images on
    disk, record in SQLite). Without one (a guest) nothing is stored: the record comes back with its
    images in memory under "_images" (PIL images: photo, heatmap, severity)."""
    crop = validate_crop(crop)
    lat = lon = None
    if user_id is None and (farm_id is not None or crop_id is not None):
        raise InvalidInput("Log in to use your saved farms.", status=401)
    if crop_id is not None:
        c = db.get_crop(user_id, crop_id)
        if c is None:
            raise InvalidInput(f"Crop record {crop_id} does not exist.", status=404)
        if c["crop"] != crop:
            raise InvalidInput(f"Crop record {crop_id} is {c['crop']}, not {crop}.")
        if farm_id is not None and farm_id != c["farm_id"]:
            raise InvalidInput(f"Crop record {crop_id} belongs to farm {c['farm_id']}, not farm {farm_id}.")
        farm_id = c["farm_id"]
    if farm_id is not None:
        farm = db.get_farm(user_id, farm_id)
        if farm is None:
            raise InvalidInput(f"Farm {farm_id} does not exist.", status=404)
        location, lat, lon = farm["location"], farm["lat"], farm["lon"]
    image = load_image(data, content_type)

    predictor = get_predictor()
    with _predict_lock:  # Grad-CAM hooks the shared model, so one explanation at a time
        res = predictor.predict(image, crop, explain=True)
    heatmap, sev = res.pop("heatmap"), res.pop("severity")
    overlay = sev.pop("overlay")
    res.pop("probabilities", None)
    weather, place, weather_error = weather_for(location, lat, lon)
    risk = risk_score(res["p_disease"], sev["percent"] if sev["leaf_found"] else 0.0,
                      res["prediction"], res["is_healthy"], weather)

    info = DISEASES[res["prediction"]]
    record = {
        "created_at": db.now_iso(), "farm_id": farm_id, "crop_id": crop_id,
        **res,
        "plant": info["plant"],
        "condition": "Healthy" if res["is_healthy"] else info["name"],
        "severity": sev, "weather": weather, "place": place, "weather_error": weather_error, "risk": risk,
    }
    if weather:
        record["weather"] = {k: v for k, v in weather.items() if k != "from_cache"}
    if user_id is None:                                    # guest: keep nothing
        record["id"], record["images"] = None, None
        record["_images"] = {"photo": image, "heatmap": heatmap, "severity": overlay}
        return record
    folder = storage.new_folder()
    record["images"] = {"photo": storage.save_image(image, folder, "photo"),
                        "heatmap": storage.save_image(heatmap, folder, "heatmap"),
                        "severity": storage.save_image(overlay, folder, "severity")}
    try:
        record["id"] = db.insert_detection(user_id, record)
    except Exception:
        storage.delete_folder(record["images"]["photo"])   # do not leave orphan files
        raise
    return record


def classify(image, crop):
    """Prediction only (no heatmap, severity, weather or storage), e.g. for the app's home page."""
    predictor = get_predictor()
    with _predict_lock:
        return predictor.predict(image, crop)


def _remove_images(image_sets):
    for images in image_sets:
        storage.delete_folder(images["photo"])


def delete_detections(user_id, detection_ids):
    """Delete some of a user's detections with their images and chat. Returns how many were deleted."""
    removed = db.delete_detections(user_id, detection_ids)
    _remove_images(removed)
    return len(removed)


def delete_detection(user_id, detection_id):
    return delete_detections(user_id, [detection_id]) == 1


def delete_all_detections(user_id, farm_id=None, crop=None):
    removed = db.delete_all_detections(user_id, farm_id, crop)
    _remove_images(removed)
    return len(removed)
