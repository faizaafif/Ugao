"""Accounts and login.

Passwords are hashed with scrypt (Python standard library) and a random salt per user; the
password itself is never stored. A login creates a random token: the browser keeps the token,
the database keeps only its SHA-256 hash, so a copy of the database cannot be used to log in.
Tokens expire after SESSION_DAYS. Repeated wrong passwords for one email are slowed down.
"""
import hashlib
import hmac
import re
import secrets
import threading
import time

from backend import db, storage
from backend.detection import InvalidInput

SESSION_DAYS = 30
MIN_PASSWORD = 8
MAX_FAILURES, LOCK_SECONDS = 5, 60
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}

_failures = {}          # email -> (count, first failure time)
_fail_lock = threading.Lock()


class AuthError(InvalidInput):
    """A login problem the user can fix (wrong password, email in use, ...)."""


# ------------------------------------------------------------------ passwords
def hash_password(password):
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, **SCRYPT)
    return f"scrypt${SCRYPT['n']}${SCRYPT['r']}${SCRYPT['p']}${salt.hex()}${digest.hex()}"


def verify_password(password, stored):
    try:
        _, n, r, p, salt, digest = stored.split("$")
        test = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p),
                              dklen=len(digest) // 2)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(test.hex(), digest)


def _check_password(password):
    if len(password or "") < MIN_PASSWORD:
        raise AuthError(f"The password must have at least {MIN_PASSWORD} characters.")
    if password.strip() != password:
        raise AuthError("The password cannot start or end with a space.")


def normalise_email(email):
    return (email or "").strip().lower()


# ------------------------------------------------------------------ accounts
def sign_up(name, email, password):
    name, email = (name or "").strip(), normalise_email(email)
    if not name:
        raise AuthError("Enter your name.")
    if len(name) > 80:
        raise AuthError("The name is too long.")
    if not EMAIL_RE.match(email) or len(email) > 200:
        raise AuthError("Enter a valid email address.")
    _check_password(password)
    if db.get_user_with_hash(email):
        raise AuthError("An account with this email already exists. Please log in.", status=409)
    try:
        return db.create_user(name, email, hash_password(password))
    except Exception as e:  # unique email race
        if "UNIQUE" in str(e):
            raise AuthError("An account with this email already exists. Please log in.", status=409) from None
        raise


def _too_many(email):
    with _fail_lock:
        count, since = _failures.get(email, (0, 0.0))
        if count >= MAX_FAILURES and time.time() - since < LOCK_SECONDS:
            return int(LOCK_SECONDS - (time.time() - since)) + 1
        if time.time() - since >= LOCK_SECONDS:
            _failures.pop(email, None)
        return 0


def _record_failure(email):
    with _fail_lock:
        count, since = _failures.get(email, (0, time.time()))
        _failures[email] = (count + 1, since)


def log_in(email, password):
    """Check the email and password. Returns the user (without the hash)."""
    email = normalise_email(email)
    wait = _too_many(email)
    if wait:
        raise AuthError(f"Too many wrong attempts. Please wait {wait} seconds and try again.", status=429)
    user = db.get_user_with_hash(email)
    # same message for unknown email and wrong password, so emails cannot be discovered
    if not user or not verify_password(password or "", user["password_hash"]):
        _record_failure(email)
        raise AuthError("The email or password is not correct.", status=401)
    with _fail_lock:
        _failures.pop(email, None)
    return {k: user[k] for k in ("id", "name", "email", "created_at")}


def change_password(user_id, current, new, keep_token=None):
    if not verify_password(current or "", db.password_hash_of(user_id) or ""):
        raise AuthError("The current password is not correct.", status=401)
    _check_password(new)
    db.update_user(user_id, password_hash=hash_password(new))
    db.delete_user_sessions(user_id, keep_hash=_token_hash(keep_token) if keep_token else None)  # log out elsewhere


def rename(user_id, name):
    name = (name or "").strip()
    if not name or len(name) > 80:
        raise AuthError("Enter your name.")
    return db.update_user(user_id, name=name)


def delete_account(user_id, password):
    """Delete the account and all its farms, detections, images and chat."""
    if not verify_password(password or "", db.password_hash_of(user_id) or ""):
        raise AuthError("The password is not correct.", status=401)
    for images in db.delete_user(user_id):
        storage.delete_folder(images["photo"])


# ------------------------------------------------------------------ sessions
def _token_hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def new_session(user_id):
    """Create a login session and return its token (give it to the browser, never store it)."""
    token = secrets.token_urlsafe(32)
    db.create_session(_token_hash(token), user_id, SESSION_DAYS)
    return token


def user_for_token(token):
    if not isinstance(token, str) or not token or len(token) > 200:
        return None
    return db.session_user(_token_hash(token))


def end_session(token):
    if token:
        db.delete_session(_token_hash(token))
