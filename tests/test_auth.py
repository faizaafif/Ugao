"""Accounts, guests and privacy. Run: python -m pytest tests/test_auth.py"""
import os

import pytest

from backend import auth, chat as backend_chat, db, detection, storage
from backend.detection import InvalidInput
from tests.fakes import PASSWORD, detect, new_user


def status_of(fn, *a, **kw):
    with pytest.raises(InvalidInput) as e:
        fn(*a, **kw)
    return e.value.status, str(e.value)


# ------------------------------------------------------------------ passwords
def test_passwords_are_hashed_with_scrypt_and_salt():
    h1, h2 = auth.hash_password("secret pass"), auth.hash_password("secret pass")
    assert h1.startswith("scrypt$") and "secret pass" not in h1 and h1 != h2      # random salt
    assert auth.verify_password("secret pass", h1) and not auth.verify_password("Secret pass", h1)
    assert not auth.verify_password("x", "not-a-hash")


# ------------------------------------------------------------------ sign up, log in, log out
def test_signup_login_session_logout():
    user = auth.sign_up("Asha", "Asha.Patil@Example.com", "good password")
    assert user["email"] == "asha.patil@example.com" and "password_hash" not in user     # stored lower case
    logged = auth.log_in("  ASHA.PATIL@example.com ", "good password")
    assert logged["id"] == user["id"] and "password_hash" not in logged
    token = auth.new_session(user["id"])
    assert auth.user_for_token(token)["name"] == "Asha"
    with db.connect() as conn:                                  # only the token's hash is stored
        assert conn.execute("SELECT COUNT(*) FROM sessions WHERE token_hash = ?", (token,)).fetchone()[0] == 0
    auth.end_session(token)
    assert auth.user_for_token(token) is None


@pytest.mark.parametrize("name, email, password", [
    ("A", "not-an-email", "good password"),
    ("A", "short@example.com", "short"),
    ("   ", "blank@example.com", "good password"),
    ("A", "space@example.com", " good password "),
])
def test_signup_validation(name, email, password):
    assert status_of(auth.sign_up, name, email, password)[0] == 400


def test_duplicate_email_and_wrong_password():
    auth.sign_up("A", "dup@example.com", "good password")
    status, msg = status_of(auth.sign_up, "B", "DUP@example.com", "good password")
    assert status == 409 and "already exists" in msg
    wrong = status_of(auth.log_in, "dup@example.com", "nope nope")
    unknown = status_of(auth.log_in, "nobody@example.com", "nope nope")
    assert wrong == unknown and wrong[0] == 401                  # does not reveal which emails exist


def test_repeated_wrong_passwords_are_slowed_down():
    auth.sign_up("L", "locked@example.com", "good password")
    for _ in range(auth.MAX_FAILURES):
        assert status_of(auth.log_in, "locked@example.com", "bad pass")[0] == 401
    status, msg = status_of(auth.log_in, "locked@example.com", "good password")
    assert status == 429 and "wait" in msg


@pytest.mark.parametrize("token", ["made-up", "", None, "x" * 500, 123])
def test_bad_tokens_give_no_user(token):
    assert auth.user_for_token(token) is None


def test_change_password_logs_out_other_sessions_and_rename():
    user = new_user()
    this, other = auth.new_session(user["id"]), auth.new_session(user["id"])
    assert status_of(auth.change_password, user["id"], "wrong one", "brand new pass")[0] == 401
    assert status_of(auth.change_password, user["id"], PASSWORD, "short")[0] == 400
    auth.change_password(user["id"], PASSWORD, "brand new pass", keep_token=this)
    assert auth.user_for_token(this) is not None and auth.user_for_token(other) is None
    assert auth.log_in(user["email"], "brand new pass")["id"] == user["id"]
    assert auth.rename(user["id"], "New Name")["name"] == "New Name"
    assert status_of(auth.rename, user["id"], "  ")[0] == 400


# ------------------------------------------------------------------ guests
def test_guest_detection_is_not_saved():
    rec = detect(None)
    assert rec["id"] is None and rec["images"] is None and set(rec["_images"]) == {"photo", "heatmap", "severity"}
    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM detections WHERE user_id IS NULL").fetchone()[0] == 0


def test_guests_cannot_use_farms_or_saved_results():
    assert status_of(detection.create_farm, None, "x", "Pune, IN")[0] == 401
    assert status_of(detect, None, farm_id=1)[0] == 401
    assert status_of(detect, None, crop_id=1)[0] == 401
    assert status_of(backend_chat.ask, None, 1, "hi")[0] == 401
    assert status_of(backend_chat.ask, None, None, "hi", context_id=1)[0] == 401


# ------------------------------------------------------------------ privacy between users
def test_users_only_see_their_own_data():
    a, b = new_user("A"), new_user("B")
    farm = detection.create_farm(a["id"], "A's farm", "Pune, IN")
    crop = db.create_crop(a["id"], farm["id"], "Tomato")
    det = detect(a, farm_id=farm["id"])
    assert db.list_farms(b["id"]) == [] and db.get_farm(b["id"], farm["id"]) is None
    assert db.create_crop(b["id"], farm["id"], "Corn") is None
    assert db.delete_crop(b["id"], crop["id"]) is False and db.delete_farm(b["id"], farm["id"]) is False
    assert db.get_detection(b["id"], det["id"]) is None
    assert detection.delete_detection(b["id"], det["id"]) is False
    assert db.list_detections(b["id"])[0] == 0 and db.dashboard(b["id"])["total"] == 0
    assert status_of(detect, b, farm_id=farm["id"])[0] == 404             # cannot use A's farm
    assert status_of(detect, b, crop_id=crop["id"])[0] == 404
    assert detection.delete_all_detections(b["id"]) == 0
    assert db.get_detection(a["id"], det["id"])["id"] == det["id"]         # A's data is untouched
    assert db.list_crops(a["id"], farm["id"])[0]["id"] == crop["id"]


# ------------------------------------------------------------------ the user's control over their history
def test_delete_selected_and_all_history():
    user = new_user()
    recs = [detect(user, crop=crop) for crop in ("Tomato", "Potato", "Apple", "Tomato")]
    photos = [storage.path_of(r["images"]["photo"]) for r in recs]
    assert all(os.path.exists(p) for p in photos)
    assert detection.delete_detections(user["id"], [recs[0]["id"], recs[1]["id"]]) == 2
    assert not os.path.exists(photos[0]) and not os.path.exists(photos[1]) and os.path.exists(photos[2])
    assert detection.delete_all_detections(user["id"], crop="Apple") == 1
    assert db.list_detections(user["id"])[0] == 1
    assert detection.delete_all_detections(user["id"]) == 1
    assert db.list_detections(user["id"])[0] == 0 and not any(os.path.exists(p) for p in photos)
    assert detection.delete_detections(user["id"], []) == 0


def test_delete_account_removes_everything():
    user = new_user()
    token = auth.new_session(user["id"])
    farm = detection.create_farm(user["id"], "Gone", "Pune, IN")
    rec = detect(user, farm_id=farm["id"])
    photo = storage.path_of(rec["images"]["photo"])
    assert status_of(auth.delete_account, user["id"], "wrong pass")[0] == 401
    auth.delete_account(user["id"], PASSWORD)
    assert not os.path.exists(photo) and auth.user_for_token(token) is None
    with db.connect() as conn:
        for table in ("farms", "detections", "chat_messages", "sessions"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table} WHERE user_id = ?", (user["id"],)).fetchone()[0] == 0


def test_first_account_receives_data_saved_before_accounts(tmp_path, monkeypatch):
    monkeypatch.setenv("UGAO_DATA_DIR", str(tmp_path))
    db.init()
    with db.connect() as conn:          # rows from before accounts existed have no owner
        conn.execute("INSERT INTO farms (name, location, created_at) VALUES ('Old farm', 'Pune, IN', '2026-01-01')")
    first = auth.sign_up("First", "first@example.com", "good password")
    second = auth.sign_up("Second", "second@example.com", "good password")
    assert [f["name"] for f in db.list_farms(first["id"])] == ["Old farm"]
    assert db.list_farms(second["id"]) == []
