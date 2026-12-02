"""Test helpers: a fake model and fake weather (fast, no network), new users and a detection shortcut."""
import io
import uuid

from PIL import Image

from backend import auth, detection

PASSWORD = "correct horse 1"


class FakePredictor:
    def predict(self, image, crop, top_k=3, explain=False):
        cls = {"Apple": "Apple___healthy", "Tomato": "Tomato___Late_blight", "Potato": "Potato___Early_blight",
               "Corn": "Corn_(maize)___Common_rust_"}[crop]
        healthy = cls.endswith("healthy")
        return {"crop": crop, "prediction": cls, "confidence": 0.9, "is_healthy": healthy,
                "p_disease": 0.05 if healthy else 0.9, "unclear": False, "unclear_reasons": [],
                "top_k": [{"class": cls, "probability": 0.9}], "probabilities": {cls: 0.9},
                "heatmap": image.copy(),
                "severity": {"percent": 0.0 if healthy else 12.0, "label": "Healthy" if healthy else "Moderate",
                             "factor": 0.0 if healthy else 0.24, "leaf_coverage": 0.4, "leaf_found": True,
                             "overlay": image.copy()}}


class FakeWeather:
    def __init__(self):
        self.calls = []

    def geocode(self, q):
        if "nowhere" in q.lower():
            raise detection.WeatherError(f"Location '{q}' was not found.")
        return {"name": q.split(",")[0], "country": "IN", "lat": 19.99, "lon": 73.79}

    def current(self, lat, lon):
        self.calls.append((lat, lon))
        return {"temp_c": 22.0, "humidity": 95.0, "rain_mm": 3.0, "description": "rain", "location": "X",
                "fetched_at": 1.0, "from_cache": False}


def new_user(name="Farmer"):
    """A brand-new account (each test gets its own)."""
    n = uuid.uuid4().hex[:12]
    return auth.sign_up(f"{name} {n}", f"user-{n}@example.com", PASSWORD)


def image_bytes(fmt="JPEG", size=(300, 300), color=(60, 140, 60)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def detect(user=None, data=None, crop="Tomato", ctype="image/jpeg", **kw):
    """Run the detection pipeline as `user` (None = guest)."""
    return detection.run_detection(data if data is not None else image_bytes(), crop, ctype,
                                   user_id=user["id"] if user else None, **kw)
