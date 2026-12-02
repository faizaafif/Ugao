"""UGAO Streamlit app: crop disease detection, severity, weather risk, farms, history dashboard and the
farming assistant, in English, Hindi and Marathi (language menu in the header).

    python -m streamlit run app.py
"""
import base64
import io
import json
import os
import re
import time
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

from backend import auth, chat as backend_chat, config as backend_config, db, detection, storage
from ml.classes import CROPS
from ml.predict import DEFAULT_CHECKPOINT, MIN_CONFIDENCE
from plant_info import DISEASE_WEATHER, DISEASES, is_healthy
from plant_info_i18n import LANGUAGES, disease_text
from ui_text import MONTHS, text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MODEL_DIR = os.path.dirname(DEFAULT_CHECKPOINT)
LOW_CONFIDENCE = 100 * MIN_CONFIDENCE  # below this (in %) the result is shown as uncertain
DEFAULT_LOCATION = backend_config.default_location()
HISTORY_PAGE = 12
ALL = "all"   # "no filter / no farm" choice in select boxes


# --------------------------------------------------------------------------- language
def lang():
    return st.session_state.get("lang") or "en"


def T(key, **values):
    return text(lang(), key, **values)


def on_language_change():
    st.query_params["lang"] = lang()


def crop_name(crop):
    return T(f"crop.{crop}")


def dtext(cls):
    """Disease name, description, treatment and prevention in the current language."""
    return disease_text(cls, lang())


def dname(cls, long=False):
    """Display name of a class; healthy leaves read 'Healthy' (or 'Healthy Tomato Leaf' when long)."""
    if is_healthy(cls):
        return T("common.healthy_leaf", plant=crop_name(DISEASES[cls]["plant"])) if long else T("common.healthy")
    return dtext(cls)["name"]


def local_time(iso):
    dt = datetime.fromisoformat(iso).astimezone()
    if lang() in MONTHS:
        return f"{dt.day} {MONTHS[lang()][dt.month - 1]} {dt.year}, {dt:%H:%M}"
    return dt.strftime("%d %b %Y, %H:%M")


def short_day(day_iso):
    d = datetime.fromisoformat(day_iso)
    return f"{d.day} {MONTHS[lang()][d.month - 1]}" if lang() in MONTHS else d.strftime("%d %b")


def reason_text(r):
    """The model explains unclear results in English; translate the known reasons."""
    if m := re.fullmatch(r"low confidence \((\d+)%\)", r):
        return T("reason.low", p=m.group(1))
    if m := re.fullmatch(r"image too small \((.+)\)", r):
        return T("reason.small", size=m.group(1))
    known = {"image too dark": "reason.dark", "image too bright / overexposed": "reason.bright",
             "image looks blurry": "reason.blurry", "two diseases look equally likely": "reason.tie"}
    return T(known[r]) if r in known else r


# --------------------------------------------------------------------------- accounts
# Anyone can check a leaf without an account (a guest: nothing is saved). Farms, history and the
# saved chat need an account. A login is remembered for 30 days in a browser cookie that holds a
# random token; the database keeps only the token's hash (see backend/auth.py).
COOKIE = "ugao_session"


def user():
    return st.session_state.get("user")


def uid():
    u = user()
    return u["id"] if u else None


def restore_login():
    """Log the user back in from the browser cookie (once per browser session), and make sure a
    login is still valid (it ends after a password change elsewhere or account deletion)."""
    if not st.session_state.get("_auth_checked"):
        st.session_state._auth_checked = True
        token = st.context.cookies.get(COOKIE)
        u = auth.user_for_token(token) if token else None
        if u:
            st.session_state.user, st.session_state.token = u, token
    elif user():
        u = auth.user_for_token(st.session_state.get("token"))
        if u is None:
            forget_login()
        else:
            st.session_state.user = u


def start_login(u):
    token = auth.new_session(u["id"])
    st.session_state.user, st.session_state.token = u, token
    st.session_state.guest_chat, st.session_state.guest_result = [], None
    secure = "; Secure" if st.context.url and st.context.url.startswith("https") else ""
    st.session_state._cookie_js = (f'document.cookie = "{COOKIE}={token}; path=/; max-age={auth.SESSION_DAYS * 86400}; '
                                   f'SameSite=Lax{secure}";')


def forget_login():
    for k in ("user", "token"):
        st.session_state.pop(k, None)
    st.session_state.guest_chat, st.session_state.guest_result = [], None
    st.session_state._cookie_js = f'document.cookie = "{COOKIE}=; path=/; max-age=0; SameSite=Lax";'


def log_out():
    auth.end_session(st.session_state.get("token"))
    forget_login()
    st.toast(T("auth.logged_out"), icon=":material/logout:")
    goto("home")


def render_cookie_script():
    """Save or clear the login cookie in the browser (Streamlit can read cookies but not set them)."""
    js = st.session_state.pop("_cookie_js", None)
    if js:
        st.html(f"<script>{js}</script>", unsafe_allow_javascript=True)


def login_gate(page_name):
    """Shown instead of Farms or History to a guest."""
    with st.container(key="card_gate"):
        html(f'<div class="ugao-h3">{ICONS["farm"]} {T("gate.title", page=page_name)}</div>'
             f'<p class="ugao-desc" style="margin-top:0">{T("gate.text")}</p>'
             f'<div class="ugao-h4" style="margin-top:14px">{T("auth.why")}</div>'
             + check_list([T(f"auth.b{i}") for i in range(1, 6)]))
        with st.container(horizontal=True, gap="small"):
            st.button(T("auth.tab_signup"), key="gate_signup", type="primary", icon=":material/person_add:",
                      on_click=goto, args=("login",), kwargs={"mode": "signup", "next": current_page()})
            st.button(T("auth.tab_login"), key="gate_login", type="secondary", icon=":material/login:",
                      on_click=goto, args=("login",), kwargs={"next": current_page()})


# --------------------------------------------------------------------------- data helpers
def metric(names, key):
    """A test-set metric written by `python -m ml.evaluate` for the app's model, as a percentage.
    names: metric files to try in order (the first that exists wins)."""
    for filename in ([names] if isinstance(names, str) else names):
        try:
            with open(os.path.join(MODEL_DIR, filename)) as f:
                return f"{100 * json.load(f)[key]:.1f}%"
        except (OSError, KeyError, ValueError):
            continue
    return "n/a"


@st.cache_data
def hero_prediction():
    path = os.path.join(ASSETS_DIR, "hero.jpg")
    best = detection.classify(Image.open(path).convert("RGB"), "Tomato")["top_k"][0]
    return best["class"], 100 * best["probability"]


def load_view(detection_id):
    """One of the user's stored detections plus its image bytes, in the shape the result page renders."""
    rec = db.get_detection(uid(), detection_id) if uid() else None
    if rec is None:
        return None
    try:
        imgs = {k: storage.read_bytes(v) for k, v in rec["images"].items()}
    except (OSError, ValueError, KeyError, TypeError):
        return None
    res = {**rec, "heatmap": imgs["heatmap"], "severity": {**rec["severity"], "overlay": imgs["severity"]}}
    return {"id": rec["id"], "created_at": rec["created_at"], "farm_id": rec.get("farm_id"), "image": imgs["photo"],
            "result": res, "risk": rec["risk"], "weather": rec["weather"], "place": rec["place"],
            "error": rec["weather_error"]}


def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


@st.cache_data
def file_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def leaf_src(class_name):
    return "data:image/jpeg;base64," + file_b64(os.path.join(ASSETS_DIR, "leaves", slug(class_name) + ".jpg"))


def jpeg_bytes(img, max_side=900):
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def bytes_src(data):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes(Image.open(io.BytesIO(data)))).decode()


@st.cache_data(max_entries=500)
def thumb_src(rel_path):
    try:
        img = Image.open(io.BytesIO(storage.read_bytes(rel_path)))
    except (OSError, ValueError):
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes(img, max_side=240)).decode()


def html(markup):
    """Render HTML. Lines are joined so Markdown never treats indentation as a code block."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def check_list(items):
    return '<ul class="ugao-check">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def goto(page, disease=None, **params):
    """Ask for a page change from a button callback. The switch happens at the start of the next run
    (st.switch_page cannot run inside a callback), so it becomes a real browser page change that the
    Back and Forward buttons follow."""
    if disease:
        params["d"] = disease
    st.session_state._goto = (page, params)


def navigate(page, **params):
    """Change page right away (from the main script, not from a callback)."""
    st.switch_page(PAGE_OBJECTS[page], query_params={"lang": lang(), **{k: str(v) for k, v in params.items()}})


def current_page():
    return st.session_state.get("page", "home")


def query_int(name):
    try:
        return int(st.query_params.get(name, ""))
    except ValueError:
        return None


LOGO_SVG = """
<svg width="34" height="34" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">
<path d="M19 34C8 33 3 22 6 7c11 1 17 9 15 25z" fill="#3fa65a"/>
<path d="M21 34c11-1 16-12 13-27-11 1-17 9-15 25z" fill="#1f6f3a"/>
<path d="M20 34V18" stroke="#fff" stroke-width="1.6" stroke-linecap="round"/>
</svg>
"""

ICONS = {
    "bolt": '<svg viewBox="0 0 24 24" width="24" height="24"><path d="M13 2 4 14h7l-1 8 9-12h-7z" fill="#1f6f3a"/></svg>',
    "leaf": '<svg viewBox="0 0 24 24" width="24" height="24"><path d="M5 19c0-9 6-14 15-14 0 9-5 15-14 15" fill="none" stroke="#1f6f3a" stroke-width="2" stroke-linecap="round"/><path d="M5 19 13 11" stroke="#1f6f3a" stroke-width="2" stroke-linecap="round"/></svg>',
    "book": '<svg viewBox="0 0 24 24" width="24" height="24"><path d="M3 5c3-1 6-1 9 1v14c-3-2-6-2-9-1zM21 5c-3-1-6-1-9 1v14c3-2 6-2 9-1z" fill="none" stroke="#1f6f3a" stroke-width="2" stroke-linejoin="round"/></svg>',
    "bulb": '<svg viewBox="0 0 24 24" width="22" height="22"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.7.7 1 1.5 1 2.5h6c0-1 .3-1.8 1-2.5A6 6 0 0 0 12 3z" fill="none" stroke="#1f6f3a" stroke-width="2" stroke-linecap="round"/></svg>',
    "sprout": '<svg viewBox="0 0 24 24" width="22" height="22"><path d="M12 21v-9M12 12C12 7 8 5 4 5c0 4 3 7 8 7zM12 12c0-4 3-7 8-7 0 5-4 7-8 7z" fill="none" stroke="#1f6f3a" stroke-width="2" stroke-linejoin="round"/></svg>',
    "warn": '<svg viewBox="0 0 24 24" width="20" height="20"><path d="M12 3 2 20h20z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="M12 10v4M12 17h.01" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
    "ok": '<svg viewBox="0 0 24 24" width="20" height="20"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/><path d="m8 12 3 3 5-6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
    "help": '<svg viewBox="0 0 24 24" width="20" height="20"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.3-1 .9-1 1.7M12 17h.01" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
    "plant": '<svg viewBox="0 0 24 24" width="22" height="22"><path d="M7 21h10l1-7H6zM12 14V8M12 8c0-3-2-5-5-5 0 3 2 5 5 5zM12 9c0-3 2-5 5-5 0 3-2 5-5 5z" fill="none" stroke="#1f6f3a" stroke-width="2" stroke-linejoin="round"/></svg>',
    "farm": '<svg viewBox="0 0 24 24" width="22" height="22"><path d="M3 21h18M5 21V10l7-5 7 5v11M9 21v-6h6v6" fill="none" stroke="#1f6f3a" stroke-width="2" stroke-linejoin="round"/></svg>',
    "pin": '<svg viewBox="0 0 24 24" width="16" height="16"><path d="M12 21s-7-6.2-7-11.5A7 7 0 0 1 19 9.5C19 14.8 12 21 12 21z" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="12" cy="9.5" r="2.5" fill="none" stroke="currentColor" stroke-width="2"/></svg>',
    "cloud": '<svg viewBox="0 0 24 24" width="18" height="18"><path d="M7 18a5 5 0 1 1 1-9.9A6 6 0 0 1 19.5 10 4 4 0 0 1 18 18z" fill="none" stroke="#1f6f3a" stroke-width="2" stroke-linejoin="round"/></svg>',
    "chart": '<svg viewBox="0 0 24 24" width="22" height="22"><path d="M4 20V4M4 20h16M8 16l4-5 3 3 5-6" fill="none" stroke="#1f6f3a" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
}

SEVERITY_STYLE = {"Healthy": "good", "Mild": "mild", "Moderate": "moderate", "Severe": "severe"}
RISK_STYLE = {"Low": "good", "Medium": "moderate", "High": "severe"}


# --------------------------------------------------------------------------- styles
CSS_PATH = os.path.join(ASSETS_DIR, "app.css")


@st.cache_data
def _read_css(mtime):  # cached per file version, so edits to app.css show up without a restart
    with open(CSS_PATH, encoding="utf-8") as f:
        return f.read()


def base_css():
    return _read_css(os.path.getmtime(CSS_PATH))


def render_css():
    drop = T("detect.drop").replace('"', '\\"')
    st.markdown(f"<style>{base_css()}\n"
                f'.st-key-card_upload [data-testid="stFileUploaderDropzoneInstructions"]::before {{ content: "{drop}"; }}'
                "</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- header
HEADER_LINKS = ["home", "about"]   # always visible in the header
MENU_LINKS = {"detect": ":material/eco:", "history": ":material/history:", "farms": ":material/agriculture:",
              "learn": ":material/menu_book:"}   # inside the hamburger menu
NAV = HEADER_LINKS + list(MENU_LINKS)


def menu_go(page, **params):
    st.session_state.nav_menu = False  # close the menu
    goto(page, **params)


def menu_log_out():
    st.session_state.nav_menu = False
    log_out()


def render_menu(current):
    """The hamburger menu: the other pages and the account links."""
    u = user()
    if u is not None:
        html(f'<div class="ugao-note" style="padding:2px 10px 10px;line-height:1.4">{T("nav.signed_in")}: '
             f'<b>{esc(u["name"])}</b><br>{esc(u["email"])}</div>')
    for page, icon in MENU_LINKS.items():
        # same key on every page (only the style changes), so Streamlit updates the button in place
        st.button(T(f"nav.{page}"), key=f"nav_{page}", icon=icon, width="stretch",
                  type="secondary" if page == current else "tertiary", on_click=menu_go, args=(page,))
    st.divider()
    if u is None:
        st.button(T("nav.login"), key="nav_auth_login", icon=":material/login:", width="stretch",
                  type="secondary" if current == "login" else "tertiary", on_click=menu_go, args=("login",))
        st.button(T("auth.tab_signup"), key="nav_auth_signup", icon=":material/person_add:", width="stretch",
                  type="tertiary", on_click=menu_go, args=("login",), kwargs={"mode": "signup"})
    else:
        st.button(T("nav.account"), key="nav_auth_account", icon=":material/person:", width="stretch",
                  type="secondary" if current == "account" else "tertiary", on_click=menu_go, args=("account",))
        st.button(T("nav.logout"), key="nav_auth_logout", icon=":material/logout:", width="stretch",
                  type="tertiary", on_click=menu_log_out)


def render_nav():
    current = current_page()
    if current == "result":
        current = st.query_params.get("from", "detect")
    with st.container(key="topnav"):
        cols = st.columns([4.2, 0.8, 0.8, 1.3, 0.62], vertical_alignment="center")
        with cols[0]:
            html(f'<div class="ugao-logo">{LOGO_SVG}UGAO</div>')
        for col, page in zip(cols[1:3], HEADER_LINKS):
            with col:
                st.button(T(f"nav.{page}"), key=f"nav_{page}", type="secondary" if page == current else "tertiary",
                          on_click=goto, args=(page,))
        with cols[3]:
            st.selectbox(T("nav.language"), list(LANGUAGES), key="lang", format_func=LANGUAGES.get,
                         on_change=on_language_change, label_visibility="collapsed", filter_mode=None)
        with cols[4]:
            in_menu = current in MENU_LINKS or current in ("login", "account")
            with st.container(key="nav_menu_box"):
                with st.popover("", icon=":material/menu:", help=T("nav.menu"), key="nav_menu", on_change="rerun",
                                type="secondary" if in_menu else "tertiary"):
                    render_menu(current)


# --------------------------------------------------------------------------- result pieces
def render_severity(sev, healthy):
    """Severity card: affected leaf area, label, bar, and the marked-up leaf on request."""
    with st.container(key="card_severity"):
        if healthy:
            html(f'<div class="ugao-sev-head"><div class="ugao-h4" style="margin:0">{ICONS["leaf"]} {T("sev.title")}</div>'
                 f'<span class="ugao-sev good">{T("sev.Healthy")}</span></div>'
                 f'<p class="ugao-note">{T("sev.healthy_note")}</p>')
            return
        if not sev["leaf_found"]:
            html(f'<div class="ugao-h4">{ICONS["leaf"]} {T("sev.title")}</div><p class="ugao-note">{T("sev.no_leaf")}</p>')
            return
        pct, style = sev["percent"], SEVERITY_STYLE[sev["label"]]
        uncertain = sev.get("uncertain", False)      # records saved before this flag existed have no key
        approx = "≈ " if uncertain else ""
        tag = f' <span class="ugao-note">({T("sev.uncertain_tag")})</span>' if uncertain else ""
        html(f"""
            <div class="ugao-sev-head">
              <div class="ugao-h4" style="margin:0">{ICONS["leaf"]} {T("sev.title")}</div>
              <span class="ugao-sev {style}">{T(f"sev.{sev['label']}")}{tag}</span>
            </div>
            <div class="ugao-sev-value"><b>{approx}{pct:.1f}%</b> {T("sev.affected")}</div>
            <div class="ugao-bar sev {style}"><div style="width:{max(min(2 * pct, 100), 1.5):.1f}%"></div></div>
            <div class="ugao-sev-scale"><span style="left:0;transform:none">0%</span>
              <span style="left:20%">10%</span><span style="left:50%">25%</span>
              <span style="left:100%;transform:translateX(-100%)">50%+</span></div>
            <p class="ugao-note" style="margin-top:2px">{T("sev.scale")}</p>
        """)
        if uncertain:
            st.warning(T("sev.uncertain"), icon=":material/info:")
        with st.expander(T("sev.show")):
            html(f'<div class="ugao-photo"><img src="{bytes_src(sev["overlay"])}" alt="{T("sev.show")}"></div>'
                 f'<p class="ugao-note">{T("sev.overlay_note")}</p>')


def weather_line(weather, place):
    loc = ", ".join(x for x in (place.get("name"), place.get("country")) if x) if place else weather.get("location", "")
    rain = T("risk.rain", mm=f'{weather["rain_mm"]:.1f}') if weather["rain_mm"] > 0 else T("risk.no_rain")
    desc = f' ({weather["description"]})' if weather.get("description") else ""
    return T("risk.weather", place=esc(loc), temp=f'{weather["temp_c"]:.0f}', hum=f'{weather["humidity"]:.0f}',
             rain=rain, desc=esc(desc), time=time.strftime("%H:%M", time.localtime(weather["fetched_at"])))


def render_risk(result):
    """Risk card: score, level, what each part contributed, and the weather used."""
    risk, weather = result["risk"], result.get("weather")
    style = RISK_STYLE[risk["level"]]
    c = risk["contributions"]
    rows = [(T("risk.p"), c["disease"]), (T("risk.s"), c["severity"])]
    if risk["weather_included"]:
        rows.append((T("risk.w"), c["weather"]))
    parts = "".join(f'<div class="ugao-alt"><span>{name}</span><b>+{pts:.1f}</b></div>' for name, pts in rows)
    if weather:
        wline = f'<p class="ugao-note">{ICONS["sprout"]} {weather_line(weather, result.get("place"))}</p>'
    else:
        wline = f'<p class="ugao-note">{T("risk.no_weather", reason=esc(result.get("error") or ""))}</p>'
    with st.container(key="card_risk"):
        html(f"""
            <div class="ugao-sev-head">
              <div class="ugao-h4" style="margin:0">{ICONS["warn"]} {T("risk.title")}</div>
              <span class="ugao-sev {style}">{T(f"level.{risk['level']}")}</span>
            </div>
            <div class="ugao-sev-value"><b>{risk["score"]:.1f}</b> / 100</div>
            <div class="ugao-bar sev {style}"><div style="width:{max(risk["score"], 1.5):.1f}%"></div></div>
            <div class="ugao-sev-scale"><span style="left:0;transform:none">0</span>
              <span style="left:30%">30</span><span style="left:70%">70</span>
              <span style="left:100%;transform:translateX(-100%)">100</span></div>
            <p class="ugao-note" style="margin-top:2px">{T("risk.scale")}</p>
            {parts}
            {wline}
            <p class="ugao-note">{T("risk.note")}</p>
        """)


def render_disease_tabs(cls):
    t = dtext(cls)
    tab_t, tab_p, tab_a = st.tabs([f":material/eco: {T('result.treatment')}", f":material/shield: {T('result.prevention')}",
                                   f":material/info: {T('result.about')}"])
    with tab_t:
        html(check_list(t["treatment"]))
    with tab_p:
        html(check_list(t["prevention"]))
    with tab_a:
        w = DISEASE_WEATHER.get(cls)
        about = f'<p class="ugao-desc">{DISEASES[cls]["about"]}</p>' if lang() == "en" else ""
        spread = (f'<p class="ugao-desc"><b>{T("learn.weather")}:</b> '
                  f'{T("weather." + w["favoured_by"], lo=w["temp"][0], hi=w["temp"][1])}</p>') if w else ""
        html(f'<p class="ugao-desc" style="margin-top:4px"><b>{T("result.cause")}</b> {DISEASES[cls]["cause"]}</p>'
             f'{spread}{about}')


# --------------------------------------------------------------------------- pages
def page_home():
    with st.container(key="hero"):
        left, right = st.columns([1.3, 1], gap="large")
        with left:
            html(f"""
                <span class="ugao-pill">{T("home.pill")}</span>
                <div class="ugao-hero-title">{T("home.title")}</div>
                <p class="ugao-hero-text">{T("home.text")}</p>
            """)
            with st.container(horizontal=True, gap="small"):
                st.button(T("home.detect"), key="cta_hero", type="primary", icon=":material/arrow_forward:",
                          icon_position="right", on_click=goto, args=("detect",))
                st.button(T("home.learn"), key="learn_hero", type="secondary", on_click=goto, args=("learn",))
        with right:
            cls, conf = hero_prediction()
            src = "data:image/jpeg;base64," + file_b64(os.path.join(ASSETS_DIR, "hero.jpg"))
            html(f"""
                <div class="ugao-visual">
                  <img src="{src}" alt="{esc(dname(cls))}">
                  <div class="grid"></div>
                  <div class="corner tl"></div><div class="corner tr"></div>
                  <div class="corner bl"></div><div class="corner br"></div>
                  <div class="ugao-badge">
                    <div class="dot">{ICONS["warn"]}</div>
                    <div><small>{T("home.badge")}</small><b>{dname(cls)}</b>
                    <small>({conf:.0f}% {T("common.confidence")})</small></div>
                  </div>
                </div>
            """)

    st.write("")
    for col, (icon, n) in zip(st.columns(3), [("bolt", 1), ("leaf", 2), ("book", 3)]):
        with col:
            html(f'<div class="ugao-card ugao-feature"><div class="ic">{ICONS[icon]}</div>'
                 f'<div><b>{T(f"home.f{n}")}</b><span>{T(f"home.f{n}t")}</span></div></div>')


def farm_label(farm_id, farms):
    if farm_id == ALL:
        return T("detect.no_farm")
    f = farms.get(farm_id)
    return f"{f['name']} · {f['location']}" if f else str(farm_id)


def page_detect():
    html(f'<div class="ugao-title">{T("detect.title")}</div><div class="ugao-sub">{T("detect.sub")}</div>')
    farms = {f["id"]: f for f in db.list_farms(uid())} if uid() else {}
    if st.session_state.get("detect_farm") not in (ALL, *farms):
        st.session_state.detect_farm = ALL           # not set yet, or the farm was deleted

    left, right = st.columns([1.6, 1], gap="large")
    with left:
        with st.container(key="card_upload"):
            crop = st.segmented_control(T("detect.crop"), CROPS, key="crop", format_func=crop_name)
            farm_id = None
            if uid() is not None:
                farm_id = st.selectbox(T("detect.farm"), [ALL, *farms], key="detect_farm",
                                       format_func=lambda i: farm_label(i, farms), filter_mode=None)
                farm_id = None if farm_id == ALL else farm_id
            location = None
            if farm_id is None:
                location = st.text_input(T("detect.location"), value=DEFAULT_LOCATION, key="farm_location",
                                         placeholder=T("detect.location_ph"))
            else:
                st.caption(T("detect.farm_used", farm=farms[farm_id]["name"], location=farms[farm_id]["location"]))
            uploaded = st.file_uploader(T("detect.upload"), type=["jpg", "jpeg", "png", "webp"],
                                        key=f"uploader_{st.session_state.upload_nonce}")
            if uploaded is not None:
                if crop is None:
                    st.warning(T("detect.need_crop"))
                else:
                    crop_id = None
                    if farm_id is not None:
                        crop_id = next((c["id"] for c in db.list_crops(uid(), farm_id) if c["crop"] == crop), None)
                    try:
                        with st.spinner(T("detect.analyzing")):
                            rec = detection.run_detection(uploaded.getvalue(), crop, content_type=uploaded.type,
                                                          farm_id=farm_id, crop_id=crop_id, location=location,
                                                          user_id=uid())
                    except detection.InvalidInput as e:
                        st.error(T("detect.bad_file", error=str(e)))
                    else:
                        st.session_state.upload_nonce += 1
                        if rec["id"] is None:          # guest: keep the result in this browser session only
                            images = rec.pop("_images")
                            st.session_state.guest_result = {
                                "record": rec, "images": {k: jpeg_bytes(v) for k, v in images.items()}}
                            navigate("result", guest=1, **{"from": "detect"})
                        navigate("result", id=rec["id"], **{"from": "detect"})
    with right:
        plants = ", ".join(crop_name(c) for c in CROPS)
        html(f"""
            <div class="ugao-card ugao-side" style="padding:24px">
              <div class="ugao-h4">{ICONS["bulb"]} {T("detect.tips")}</div>
              {check_list([T(f"detect.tip{i}") for i in range(1, 6)])}
              <hr>
              <div class="ugao-h4">{ICONS["sprout"]} {T("detect.supported")}</div>
              <p>{T("detect.supported_t", plants=plants, n=len(DISEASES))}</p>
            </div>
        """)
        if uid() is not None:
            st.write("")
            st.button(T("detect.add_farm"), key="detect_add_farm", type="secondary", icon=":material/add:",
                      on_click=goto, args=("farms",))


def guest_view():
    """The guest's latest result (kept in this browser session only), in the result page's shape."""
    g = st.session_state.get("guest_result")
    if not g:
        return None
    rec, imgs = g["record"], g["images"]
    res = {**rec, "heatmap": imgs["heatmap"], "severity": {**rec["severity"], "overlay": imgs["severity"]}}
    return {"id": None, "created_at": rec["created_at"], "farm_id": None, "image": imgs["photo"], "result": res,
            "risk": rec["risk"], "weather": rec["weather"], "place": rec["place"], "error": rec["weather_error"]}


def page_result():
    is_guest_result = st.query_params.get("guest") == "1"
    if is_guest_result:
        result = guest_view()
        if not result:
            navigate("detect")       # the guest result is gone (new browser session)
    else:
        rid = query_int("id")
        if uid() is None:
            navigate("login", next="history")      # saved results need an account
        result = load_view(rid) if rid is not None else None
        if not result:
            navigate("history")      # unknown or deleted record, or another user's

    back = st.query_params.get("from", "detect")
    if back not in NAV:
        back = "detect"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(T("common.back_to", page=T(f"nav.{back}")), key="back_detect", type="tertiary",
                  icon=":material/arrow_back:", on_click=goto, args=(back,))
        st.space("stretch")
        if not is_guest_result:
            with st.popover(T("result.delete"), icon=":material/delete:", type="tertiary"):
                st.write(T("result.delete_q"))
                st.button(T("common.delete"), key="confirm_delete", type="primary", on_click=delete_result,
                          args=(result["id"], back))
    if is_guest_result:
        html(f'<div class="ugao-h1">{T("result.title")}</div>')
        with st.container(key="guest_saved_note"):
            st.warning(T("result.not_saved"))
        st.write("")
    else:
        html(f'<div class="ugao-h1">{T("result.title")}</div>'
             f'<div class="ugao-sub" style="text-align:left;margin-top:-6px">'
             f'{T("result.saved", date=local_time(result["created_at"]), id=result["id"])}</div>')

    res = result["result"]
    preds = [(t["class"], 100 * t["probability"]) for t in res["top_k"]]
    cls, conf = preds[0]
    healthy = is_healthy(cls)
    if res["unclear"]:
        status = f'<span class="ugao-status unsure">{ICONS["help"]} {T("status.unclear")}</span>'
    elif healthy:
        status = f'<span class="ugao-status good">{ICONS["ok"]} {T("status.healthy")}</span>'
    else:
        kind = "status.pest" if DISEASES[cls]["cause"].startswith("Pest") else "status.disease"
        status = f'<span class="ugao-status bad">{ICONS["warn"]} {T(kind)}</span>'
    level = "high" if conf >= 80 else "mid" if conf >= LOW_CONFIDENCE else "low"

    left, right = st.columns([1, 1.9], gap="large")
    with left:
        html(f"""
            <div class="ugao-card" style="padding:12px">
              <div class="ugao-pair">
                <div class="ugao-photo"><img src="{bytes_src(result["image"])}" alt="{T("result.photo")}">
                  <span>{T("result.photo")}</span></div>
                <div class="ugao-photo"><img src="{bytes_src(res["heatmap"])}" alt="{T("result.heatmap")}">
                  <span>{T("result.heatmap")}</span></div>
              </div>
              <p class="ugao-note" style="margin:10px 4px 2px">{T("result.heatmap_note")}</p>
            </div>
        """)
        st.write("")
        render_severity(res["severity"], healthy)
        st.write("")
        farm = db.get_farm(uid(), result["farm_id"]) if result.get("farm_id") and uid() else None
        farm_row = f'<tr><td>{T("result.farm")}</td><td>{esc(farm["name"])}</td></tr>' if farm else ""
        html(f"""
            <div class="ugao-card ugao-info" style="padding:20px 22px">
              <div class="ugao-h4">{ICONS["plant"]} {T("result.info")}</div>
              <table>
                <tr><td>{T("result.plant")}</td><td>{crop_name(res["crop"])}</td></tr>
                <tr><td>{T("result.condition")}</td><td>{dname(cls)}</td></tr>
                <tr><td>{T("result.confidence")}</td><td>{conf:.1f}%</td></tr>
                {farm_row}
              </table>
            </div>
        """)

    with right:
        with st.container(key="card_result"):
            note = ""
            if res["unclear"]:
                reasons = "; ".join(reason_text(r) for r in res["unclear_reasons"])
                note = f'<p class="ugao-note">{T("result.unclear", reasons=reasons, crop=crop_name(res["crop"]))}</p>'
            html(f"""
                {status}
                <div class="ugao-result-name">{dname(cls, long=True)}</div>
                <span class="ugao-conf {level}">{T("result.conf", p=f"{conf:.1f}")}</span>
                <p class="ugao-desc">{dtext(cls)["description"]}</p>
                {note}
            """)
            render_disease_tabs(cls)
            alts = "".join(
                f'<div class="ugao-alt"><span>{crop_name(DISEASES[c]["plant"])} &middot; {dname(c)}</span>'
                f'<b>{p:.1f}%</b></div><div class="ugao-bar"><div style="width:{max(p, 1):.1f}%"></div></div>'
                for c, p in preds)
            with st.expander(T("result.top")):
                html(alts)

        st.write("")
        render_risk(result)
        st.write("")
        with st.container(horizontal=True, gap="small"):
            st.button(T("result.another"), key="again", type="primary", icon=":material/photo_camera:",
                      on_click=goto, args=("detect",))
            st.button(T("result.more", name=dname(cls, long=True)), key="learn_more", type="secondary",
                      on_click=goto, args=("learn", cls))


def open_result(detection_id, origin):
    goto("result", id=detection_id, **{"from": origin})


def delete_result(detection_id, back):
    detection.delete_detection(uid(), detection_id)
    st.toast(T("result.deleted"), icon=":material/delete:")
    goto(back)


# --------------------------------------------------------------------------- history (with dashboard)
def hbars(rows):
    """Horizontal bars: rows of (label, value, style)."""
    top = max([1] + [v for _, v, _ in rows])
    return '<div class="ugao-hbars">' + "".join(
        f'<div class="ugao-hbar"><div class="lbl"><span>{esc(label)}</span><b>{value}</b></div>'
        f'<div class="track"><div class="fill {style}" style="width:{max(2, 100 * value / top):.1f}%"></div></div></div>'
        for label, value, style in rows) + "</div>"


def risk_trend_chart(trend):
    """Average risk per day (0-100) with dashed Low/Medium/High boundaries at 30 and 70."""
    df = pd.DataFrame(trend)
    df["day"] = df["date"].map(short_day)
    x = alt.X("day:O", sort=list(df["day"]), axis=alt.Axis(title=None, labelAngle=0, ticks=False))
    y = alt.Y("avg_risk:Q", scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(title=None, values=[0, 30, 70, 100]))
    tooltip = [alt.Tooltip("day:O", title=T("hist.day")), alt.Tooltip("avg_risk:Q", title=T("hist.avg"), format=".0f"),
               alt.Tooltip("max_risk:Q", title=T("hist.max"), format=".0f"),
               alt.Tooltip("detections:Q", title=T("hist.count"))]
    base = alt.Chart(df).encode(x=x, y=y)
    line = base.mark_line(color="#1f6f3a", strokeWidth=2)
    points = base.mark_circle(size=80, color="#1f6f3a", stroke="#ffffff", strokeWidth=2, opacity=1).encode(tooltip=tooltip)
    rules = alt.Chart(pd.DataFrame({"v": [30, 70]})).mark_rule(color="#9fb59c", strokeDash=[4, 4]).encode(y="v:Q")
    return (rules + line + points).properties(height=230).configure_view(stroke=None).configure_axis(
        labelColor="#5a6b5f", domainColor="#cfdacd", gridColor="#eef3ec", labelFontSize=12)


def delete_selected(ids):
    n = detection.delete_detections(uid(), ids)
    for i in ids:
        st.session_state.pop(f"hist_sel_{i}", None)
    st.toast(T("hist.deleted", n=n), icon=":material/delete:")


def delete_all_shown(farm_id, crop):
    n = detection.delete_all_detections(uid(), farm_id, crop)
    for k in [k for k in st.session_state if str(k).startswith("hist_sel_")]:
        st.session_state.pop(k, None)
    st.toast(T("hist.deleted", n=n), icon=":material/delete:")


def page_history():
    html(f'<div class="ugao-title">{T("hist.title")}</div><div class="ugao-sub">{T("hist.sub")}</div>')
    if uid() is None:
        login_gate(T("nav.history"))
        return
    farms = {f["id"]: f for f in db.list_farms(uid())}
    f1, f2, _ = st.columns([1, 1, 2])
    with f1:
        # ALL (not None) for "everything": a None option makes Streamlit add a confusing clear button
        if st.session_state.get("hist_farm") not in (ALL, *farms):
            st.session_state.hist_farm = ALL
        farm_id = st.selectbox(T("nav.farms"), [ALL, *farms], key="hist_farm", label_visibility="collapsed",
                               format_func=lambda i: T("common.all_farms") if i == ALL else farms[i]["name"], filter_mode=None)
    with f2:
        crop = st.selectbox(T("result.plant"), [ALL, *CROPS], key="hist_crop", label_visibility="collapsed",
                            format_func=lambda c: T("common.all_crops") if c == ALL else crop_name(c), filter_mode=None)
    farm_id = None if farm_id == ALL else farm_id
    crop = None if crop == ALL else crop

    d = db.dashboard(uid(), farm_id, 30, crop)
    stats = [(d["total"], "stat.total"), (d["diseased"], "stat.diseased"), (d["healthy"], "stat.healthy"),
             (d["risk_levels"]["High"], "stat.high")]
    for col, (value, key) in zip(st.columns(4), stats):
        with col:
            html(f'<div class="ugao-card ugao-stat"><b>{value}</b><span>{T(key)}</span></div>')
    st.write("")

    if not d["total"]:
        st.info(T("hist.none_match") if (farm_id or crop) else T("hist.empty"))
        st.button(T("home.detect"), key="hist_cta", type="primary", icon=":material/arrow_forward:",
                  icon_position="right", on_click=goto, args=("detect",))
        return

    left, right = st.columns([1.4, 1], gap="medium")
    with left:
        with st.container(key="card_trend"):
            html(f'<div class="ugao-h4" style="margin-bottom:2px">{ICONS["chart"]} {T("hist.trend")}</div>'
                 f'<p class="ugao-note" style="margin:0 0 8px">{T("hist.trend_sub")}</p>')
            if d["trend"]:
                st.altair_chart(risk_trend_chart(d["trend"]), width="stretch", theme=None)
    with right:
        with st.container(key="card_levels"):
            html(f'<div class="ugao-h4">{T("hist.levels")}</div>' + hbars(
                [(T(f"level.{lv}"), d["risk_levels"][lv], RISK_STYLE[lv]) for lv in ("Low", "Medium", "High")]))
        st.write("")
        with st.container(key="card_top"):
            html(f'<div class="ugao-h4">{T("hist.top")}</div>' + hbars(
                [(f'{crop_name(DISEASES[c["prediction"]]["plant"])} · {dname(c["prediction"])}', c["count"],
                  "good" if is_healthy(c["prediction"]) else "brand") for c in d["top_conditions"]]))

    st.write("")
    limit = st.session_state.setdefault("hist_limit", HISTORY_PAGE)
    total, items = db.list_detections(uid(), farm_id=farm_id, crop=crop, limit=limit)
    selected = [r["id"] for r in items if st.session_state.get(f"hist_sel_{r['id']}")]
    with st.container(horizontal=True, vertical_alignment="center", key="hist_tools"):
        html(f'<div class="ugao-h3" style="margin:0">{T("hist.list")}</div>')
        st.space("stretch")
        with st.popover(T("hist.delete_selected", n=len(selected)), icon=":material/delete:",
                        disabled=not selected):
            st.write(T("hist.delete_selected_q", n=len(selected)))
            st.button(T("common.delete"), key="hist_del_sel", type="primary", on_click=delete_selected, args=(selected,))
        with st.popover(T("hist.delete_all", n=total), icon=":material/delete_sweep:", type="tertiary"):
            st.write(T("hist.delete_all_q", n=total))
            st.button(T("common.delete"), key="hist_del_all", type="primary", on_click=delete_all_shown,
                      args=(farm_id, crop))
    st.caption(T("hist.manage"))
    per_row = 4
    for start in range(0, len(items), per_row):
        for col, rec in zip(st.columns(per_row), items[start:start + per_row]):
            with col, st.container(key=f"card_dz_hist_{rec['id']}"):
                risk, sev = rec["risk"], rec["severity"]
                tags = f'<span class="ugao-sev {RISK_STYLE[risk["level"]]}">{T(f"level.{risk["level"]}")} · {risk["score"]:.0f}</span>'
                if rec["unclear"]:
                    tags += f' <span class="ugao-sev unsure">{T("common.unclear")}</span>'
                farm_txt = f' &middot; {esc(farms[rec["farm_id"]]["name"])}' if rec.get("farm_id") in farms else ""
                pct = f" ({sev['percent']:.1f}%)" if sev["leaf_found"] and not rec["is_healthy"] else ""
                html(f"""
                    <div class="ugao-dz">
                      <img src="{thumb_src(rec['images']['photo'])}" alt="">
                      <div class="row"><b>{dname(rec['prediction'])}</b>
                      <span class="ugao-tag {rec['crop'].lower()}">{crop_name(rec['crop'])}</span></div>
                      <p>{local_time(rec['created_at'])}{farm_txt}<br>{T("hist.severity")}: {T(f"sev.{sev['label']}")}{pct}
                      &middot; {100 * rec['confidence']:.0f}% {T("common.confidence")}</p>
                      <div>{tags}</div>
                    </div>
                """)
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.checkbox(T("hist.select"), key=f"hist_sel_{rec['id']}")
                    st.space("stretch")
                    st.button(T("common.view"), key=f"hist_view_{rec['id']}", type="tertiary",
                              icon=":material/arrow_forward:", icon_position="right",
                              on_click=open_result, args=(rec["id"], "history"))
    if total > len(items):
        st.button(T("hist.more", n=total - len(items)), key="hist_more", type="secondary",
                  on_click=lambda: st.session_state.update(hist_limit=limit + HISTORY_PAGE))


# --------------------------------------------------------------------------- farms
def check_on_farm(farm_id):
    st.session_state.detect_farm = farm_id
    goto("detect")


def delete_farm(farm_id):
    db.delete_farm(uid(), farm_id)
    st.toast(T("farms.deleted"), icon=":material/delete:")


def delete_crop(crop_id):
    db.delete_crop(uid(), crop_id)


@st.cache_data(ttl=600, show_spinner=False)
def farm_weather(location, lat, lon):
    w, place, _ = detection.weather_for(location, lat, lon)
    return w


def render_farm(farm):
    with st.container(key=f"card_farm_{farm['id']}"):
        located = T("farms.located") if farm["lat"] is not None else T("farms.not_located")
        total, _ = db.list_detections(uid(), farm_id=farm["id"], limit=1)
        html(f"""
            <div class="ugao-sev-head">
              <div class="ugao-h4" style="margin:0">{ICONS["farm"]} {esc(farm["name"])}</div>
              <span class="ugao-sev good">{T("farms.detections", n=total)}</span>
            </div>
            <p class="ugao-note" style="margin:0">{ICONS["pin"]} {esc(farm["location"])} &middot; {located}</p>
        """)
        w = farm_weather(farm["location"], farm["lat"], farm["lon"])
        if w:
            html(f'<div class="ugao-weather">{ICONS["cloud"]} {T("farms.weather_now")}: {w["temp_c"]:.0f}°C &middot; '
                 f'{w["humidity"]:.0f}%{" &middot; " + esc(w["description"]) if w.get("description") else ""}</div>')
        html(f'<div class="ugao-h4" style="margin:14px 0 6px;font-size:0.98rem">{T("farms.crops")}</div>')
        crops = db.list_crops(uid(), farm["id"])
        if not crops:
            st.caption(T("farms.no_crops"))
        for c in crops:
            with st.container(horizontal=True, vertical_alignment="center", key=f"farm_crop_{c['id']}"):
                extra = [esc(c["variety"])] if c.get("variety") else []
                if c.get("planted_on"):
                    extra.append(T("farms.sown_on", date=short_day(c["planted_on"]) + " " + c["planted_on"][:4]))
                html(f'<span class="ugao-tag {c["crop"].lower()}">{crop_name(c["crop"])}</span> '
                     f'<span class="ugao-note">{" · ".join(extra)}</span>')
                st.space("stretch")
                st.button("", key=f"del_crop_{c['id']}", type="tertiary", icon=":material/close:",
                          help=T("common.delete"), on_click=delete_crop, args=(c["id"],))
        with st.container(horizontal=True, gap="small"):
            st.button(T("farms.check"), key=f"farm_check_{farm['id']}", type="primary", icon=":material/photo_camera:",
                      on_click=check_on_farm, args=(farm["id"],))
            with st.popover(T("farms.add_crop"), icon=":material/add:"):
                with st.form(f"crop_form_{farm['id']}", clear_on_submit=True, border=False):
                    crop = st.selectbox(T("result.plant"), CROPS, format_func=crop_name, filter_mode=None)
                    variety = st.text_input(T("farms.variety"), max_chars=100)
                    sown = st.date_input(T("farms.sown"), value=None, format="DD/MM/YYYY")
                    if st.form_submit_button(T("farms.add_crop"), type="primary"):
                        db.create_crop(uid(), farm["id"], crop, variety.strip() or None,
                                       sown.isoformat() if sown else None)
                        st.rerun()
            with st.popover(T("farms.delete"), icon=":material/delete:", type="tertiary"):
                st.write(T("farms.delete_q"))
                st.button(T("common.delete"), key=f"farm_del_{farm['id']}", type="primary",
                          on_click=delete_farm, args=(farm["id"],))


def page_farms():
    html(f'<div class="ugao-title">{T("farms.title")}</div><div class="ugao-sub">{T("farms.sub")}</div>')
    if uid() is None:
        login_gate(T("nav.farms"))
        return
    with st.container(key="card_farm_new"):
        html(f'<div class="ugao-h4">{ICONS["farm"]} {T("farms.new")}</div>')
        with st.form("new_farm", clear_on_submit=True, border=False):
            c1, c2 = st.columns(2)
            with c1:
                name = st.text_input(T("farms.name"), placeholder=T("farms.name_ph"), max_chars=100)
            with c2:
                location = st.text_input(T("farms.location"), placeholder=T("farms.location_ph"), max_chars=200,
                                         help=T("farms.location_help"))
            submitted = st.form_submit_button(T("farms.save"), type="primary", icon=":material/add:")
        if submitted:
            try:
                detection.create_farm(uid(), name, location)
            except detection.InvalidInput as e:
                st.error(str(e))
            else:
                st.toast(T("farms.saved"), icon=":material/check:")
    st.write("")
    farms = db.list_farms(uid())
    if not farms:
        st.info(T("farms.empty"))
        return
    for start in range(0, len(farms), 2):
        cols = st.columns(2, gap="medium")
        for col, farm in zip(cols, farms[start:start + 2]):
            with col:
                render_farm(farm)


# --------------------------------------------------------------------------- log in / sign up and account
def after_login(u, welcome=True):
    start_login(u)
    if welcome:
        st.toast(T("auth.welcome", name=u["name"].split()[0]), icon=":material/waving_hand:")
    nxt = st.query_params.get("next", "home")
    navigate(nxt if nxt in ("home", "detect", "history", "farms", "learn", "about", "account") else "home")


def page_login():
    if uid() is not None:
        navigate("account")
    mode = st.query_params.get("mode", "login")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        with st.container(key="card_auth"):
            choice = st.segmented_control(
                T("auth.tab_login"), ["login", "signup"], default="signup" if mode == "signup" else "login",
                format_func=lambda m: T(f"auth.tab_{m}"), key="auth_mode", label_visibility="collapsed")
            if (choice or "login") == "login":
                html(f'<div class="ugao-h3" style="margin:10px 0 2px">{T("auth.title_login")}</div>'
                     f'<p class="ugao-note" style="margin:0 0 12px">{T("auth.sub_login")}</p>')
                with st.form("login_form", border=False):
                    email = st.text_input(T("auth.email"), max_chars=200, autocomplete="email")
                    password = st.text_input(T("auth.password"), type="password", max_chars=200,
                                             autocomplete="current-password")
                    go = st.form_submit_button(T("auth.login_btn"), type="primary", icon=":material/login:",
                                               width="stretch")
                if go:
                    try:
                        u = auth.log_in(email, password)
                    except auth.AuthError as e:
                        st.error(str(e))
                    else:
                        after_login(u)
            else:
                html(f'<div class="ugao-h3" style="margin:10px 0 2px">{T("auth.title_signup")}</div>'
                     f'<p class="ugao-note" style="margin:0 0 12px">{T("auth.sub_signup")}</p>')
                with st.form("signup_form", border=False):
                    name = st.text_input(T("auth.name"), max_chars=80, autocomplete="name")
                    email = st.text_input(T("auth.email"), max_chars=200, autocomplete="email")
                    password = st.text_input(T("auth.password"), type="password", max_chars=200,
                                             help=T("auth.password_help"), autocomplete="new-password")
                    password2 = st.text_input(T("auth.password2"), type="password", max_chars=200,
                                              autocomplete="new-password")
                    go = st.form_submit_button(T("auth.signup_btn"), type="primary", icon=":material/person_add:",
                                               width="stretch")
                if go:
                    if password != password2:
                        st.error(T("auth.mismatch"))
                    else:
                        try:
                            u = auth.sign_up(name, email, password)
                        except auth.AuthError as e:
                            st.error(str(e))
                        else:
                            after_login(u)
    with right:
        html(f"""
            <div class="ugao-card ugao-side" style="padding:24px">
              <div class="ugao-h4">{ICONS["sprout"]} {T("auth.why")}</div>
              {check_list([T(f"auth.b{i}") for i in range(1, 6)])}
              <hr><p>{T("auth.guest_note")}</p>
            </div>
        """)


def save_name():
    try:
        st.session_state.user = auth.rename(uid(), st.session_state.get("acct_name", ""))
        st.toast(T("acct.saved"), icon=":material/check:")
    except auth.AuthError as e:
        st.session_state._acct_error = str(e)


def password_dialog():
    """Change password, shown in a pop-up window from the account Settings menu."""
    with st.form("password_form", clear_on_submit=True, border=False):
        cur = st.text_input(T("acct.current"), type="password", autocomplete="current-password")
        new = st.text_input(T("acct.new"), type="password", help=T("auth.password_help"),
                            autocomplete="new-password")
        new2 = st.text_input(T("auth.password2"), type="password", autocomplete="new-password")
        go = st.form_submit_button(T("acct.password"), type="primary", width="stretch")
    if go:
        if new != new2:
            st.error(T("auth.mismatch"))
        else:
            try:
                auth.change_password(uid(), cur, new, keep_token=st.session_state.get("token"))
            except auth.AuthError as e:
                st.error(str(e))
            else:
                st.success(T("acct.changed"))


def delete_account_dialog():
    """Delete the account, shown in a pop-up window from the account Settings menu."""
    with st.container(key="card_danger"):
        html(f'<p class="ugao-note" style="margin:0 0 10px">{T("acct.delete_t")}</p>')
        with st.form("delete_account_form", clear_on_submit=True, border=False):
            pw = st.text_input(T("acct.confirm"), type="password", autocomplete="current-password")
            go = st.form_submit_button(T("acct.delete_btn"), type="primary", icon=":material/delete_forever:",
                                       width="stretch")
    if go:
        try:
            auth.delete_account(uid(), pw)
        except auth.AuthError as e:
            st.error(str(e))
        else:
            forget_login()
            st.toast(T("acct.deleted"), icon=":material/delete_forever:")
            goto("home")
            st.rerun()  # closes the window and reruns the whole app, which then goes home


def open_account_window(which):
    st.session_state.acct_menu = False  # close the Settings menu
    st.session_state._acct_window = which


def page_account():
    if uid() is None:
        navigate("login", next="account")
    u = user()
    html(f'<div class="ugao-title">{T("acct.title")}</div><div class="ugao-sub">{T("acct.sub")}</div>')
    if err := st.session_state.pop("_acct_error", None):
        st.error(err)
    with st.container(horizontal=True, horizontal_alignment="right", key="acct_menu_row"):
        with st.popover(T("acct.menu"), icon=":material/settings:", key="acct_menu", on_change="rerun"):
            st.button(T("acct.password"), key="acct_menu_password", type="tertiary", icon=":material/lock_reset:",
                      on_click=open_account_window, args=("password",))
            st.button(T("acct.delete"), key="acct_menu_delete", type="tertiary", icon=":material/delete_forever:",
                      on_click=open_account_window, args=("delete",))
    # the window is opened outside the menu (and after closing it), so the menu doesn't cover it
    window = st.session_state.pop("_acct_window", None)
    if window == "password":
        st.dialog(T("acct.password"))(password_dialog)()
    elif window == "delete":
        st.dialog(T("acct.delete"))(delete_account_dialog)()
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(key="card_profile"):
            html(f'<div class="ugao-h4">{ICONS["plant"]} {T("acct.profile")}</div>'
                 f'<p class="ugao-note" style="margin:0 0 10px">{esc(u["email"])} &middot; '
                 f'{T("acct.member", date=local_time(u["created_at"]).split(",")[0])}</p>')
            st.text_input(T("auth.name"), value=u["name"], key="acct_name", max_chars=80)
            st.button(T("acct.save_name"), key="acct_save_name", type="secondary", on_click=save_name)
    with right:
        total, _ = db.list_detections(uid(), limit=1)
        with st.container(key="card_data"):
            html(f'<div class="ugao-h4">{ICONS["chart"]} {T("acct.data")}</div>'
                 f'<p class="ugao-desc" style="margin:0 0 10px">{T("acct.data_t", d=total, f=len(db.list_farms(uid())))}</p>')
            with st.container(horizontal=True, gap="small"):
                st.button(T("nav.history"), key="acct_history", type="secondary", icon=":material/history:",
                          on_click=goto, args=("history",))
                st.button(T("nav.farms"), key="acct_farms", type="secondary", icon=":material/agriculture:",
                          on_click=goto, args=("farms",))
                st.button(T("nav.logout"), key="acct_logout", type="tertiary", icon=":material/logout:",
                          on_click=log_out)


# --------------------------------------------------------------------------- learn
def page_learn():
    sel = st.query_params.get("d")
    if sel in DISEASES:
        return page_learn_detail(sel)

    html(f'<div class="ugao-title">{T("learn.title")}</div><div class="ugao-sub">{T("learn.sub")}</div>')
    s_col, p_col = st.columns([3, 1])
    with s_col:
        query = st.text_input(T("learn.search"), placeholder=T("learn.search"), label_visibility="collapsed",
                              icon=":material/search:")
    with p_col:
        plant = st.selectbox(T("result.plant"), [ALL, *CROPS], label_visibility="collapsed",
                             format_func=lambda c: T("learn.all") if c == ALL else crop_name(c), filter_mode=None)
        plant = None if plant == ALL else plant
    show_healthy = st.toggle(T("learn.healthy"), value=False)

    q = query.strip().lower()

    def matches(c, d):
        t = dtext(c)
        hay = f'{d["name"]} {d["plant"]} {d["short"]} {d["cause"]} {t["name"]} {t["plant"]} {crop_name(d["plant"])}'
        return not q or q in hay.lower()

    items = [c for c, d in DISEASES.items()
             if (show_healthy or not is_healthy(c)) and (plant is None or d["plant"] == plant) and matches(c, d)]
    if not items:
        st.info(T("learn.none"))
        return

    per_row = 4
    for start in range(0, len(items), per_row):
        for col, cls in zip(st.columns(per_row), items[start:start + per_row]):
            d = DISEASES[cls]
            short = d["short"] if lang() == "en" else dtext(cls)["description"]
            with col:
                with st.container(key=f"card_dz_{slug(cls)}"):
                    html(f"""
                        <div class="ugao-dz">
                          <img src="{leaf_src(cls)}" alt="">
                          <div class="row"><b>{dname(cls)}</b>
                          <span class="ugao-tag {d['plant'].lower()}">{crop_name(d['plant'])}</span></div>
                          <p class="clamp">{short}</p>
                        </div>
                    """)
                    st.button(T("common.view"), key=f"view_{slug(cls)}", type="tertiary",
                              icon=":material/arrow_forward:", icon_position="right",
                              on_click=goto, args=("learn", cls))


def page_learn_detail(cls):
    d = DISEASES[cls]
    st.button(T("learn.back"), key="back_learn", type="tertiary", icon=":material/arrow_back:",
              on_click=goto, args=("learn",))
    left, right = st.columns([1, 1.9], gap="large")
    with left:
        html(f'<div class="ugao-card" style="padding:12px"><div class="ugao-photo">'
             f'<img src="{leaf_src(cls)}" alt=""><span>{T("learn.example")}</span></div></div>')
    with right:
        with st.container(key="card_learn_detail"):
            html(f"""
                <span class="ugao-tag {d['plant'].lower()}">{crop_name(d['plant'])}</span>
                <div class="ugao-result-name">{dname(cls, long=True)}</div>
                <p class="ugao-desc">{dtext(cls)['description']}</p>
            """)
            render_disease_tabs(cls)


# --------------------------------------------------------------------------- about
def page_about():
    html(f'<div class="ugao-title">{T("about.title")}</div><div class="ugao-sub">{T("about.sub")}</div>')
    # measured as the app predicts (crop selected, ml.predict TTA views); single-view files as fallback
    stats = [(metric(("plantvillage_field_tta_metrics.json", "plantvillage_field_metrics.json"),
                     "crop_restricted_accuracy"), T("about.lab")),
             (metric(("plantdoc_field_tta_metrics.json", "plantdoc_field_metrics.json"),
                     "crop_restricted_accuracy"), T("about.field")),
             (str(len(DISEASES)), T("about.conditions")), (str(len(CROPS)), T("about.crops"))]
    for col, (value, label) in zip(st.columns(4), stats):
        with col:
            html(f'<div class="ugao-card ugao-stat"><b>{value}</b><span>{label}</span></div>')

    st.write("")
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(key="card_how"):
            steps = "".join(f'<div class="ugao-step"><div class="n">{i}</div><div><b>{T(f"about.s{i}")}</b>'
                            f'<p>{T(f"about.s{i}t")}</p></div></div>' for i in (1, 2, 3))
            html(f'<div class="ugao-h3">{T("about.how")}</div>{steps}')
    with right:
        with st.container(key="card_note"):
            html(f'<div class="ugao-h3">{T("about.know")}</div>'
                 + check_list([T("about.k1", n=len(DISEASES)), T("about.k2"), T("about.k3"), T("about.k4")]))


# --------------------------------------------------------------------------- chat assistant
# A floating "Ask Ugao" button on every page opens one app-wide conversation (Google Gemini when
# GEMINI_API_KEY is set, otherwise or as a fallback Llama 3.1 8B via Ollama). It answers farming and
# app questions only, replies in the app's language, and knows what the current page shows.
@st.cache_data(ttl=30, show_spinner=False)
def chat_status():
    return backend_chat.status()


def toggle_chat():
    st.session_state.chat_open = not st.session_state.get("chat_open", False)


def clear_chat():
    if uid() is None:
        st.session_state.guest_chat = []
    else:
        backend_chat.clear(uid(), None)


def chat_context():
    """(saved detection id, record) of the result on screen, if any. For a guest's unsaved result
    the id is None and the record comes from the browser session."""
    if current_page() != "result":
        return None, None
    if st.query_params.get("guest") == "1":
        g = st.session_state.get("guest_result")
        return (None, g["record"]) if g else (None, None)
    rid = query_int("id")
    rec = db.get_detection(uid(), rid) if (rid is not None and uid()) else None
    return (rid, rec) if rec else (None, None)


def render_chat_widget():
    is_open = st.session_state.get("chat_open", False)
    with st.container(key="chat_fab"):
        st.button("" if is_open else T("chat.fab"), key="chat_toggle", type="primary", on_click=toggle_chat,
                  icon=":material/close:" if is_open else ":material/forum:",
                  help=T("chat.close") if is_open else T("chat.open"))
    if not is_open:
        return

    with st.container(key="chat_panel"):
        with st.container(horizontal=True, vertical_alignment="center", key="chat_head"):
            html(f'<div class="ugao-chat-title">{ICONS["leaf"]}<div><b>{T("chat.title")}</b>'
                 f'<span>{T("chat.sub")}</span></div></div>')
            st.space("stretch")
            st.button("", key="chat_clear", type="tertiary", icon=":material/delete_sweep:", help=T("chat.clear"),
                      on_click=clear_chat)

        status = chat_status()
        if status["available"]:
            backend_chat.warm_up_in_background(language=lang())   # load the model now, before the first question
        else:
            st.caption(f'{T("chat.offline")}  \n_{status["reason"]}_')

        ctx, ctx_rec = chat_context()
        if ctx_rec is not None:
            what = f'{crop_name(ctx_rec["crop"])} · {dname(ctx_rec["prediction"])}'
            about = T("chat.about", what=what, id=ctx) if ctx else what
            html(f'<div class="ugao-chat-ctx">{ICONS["sprout"]} {about}</div>')

        # logged in: the chat is saved in the account; guest: it lives only in this browser session
        guest = uid() is None
        messages = st.session_state.setdefault("guest_chat", []) if guest else db.list_chat_messages(uid(), None)
        with st.container(height=340, key="chat_messages"):
            for m in messages:
                with st.chat_message(m["role"], avatar=":material/eco:" if m["role"] == "assistant" else None):
                    st.markdown(m["content"])
            live = st.container()   # the new question and its answer appear here

        question = None
        if not messages:
            keys = ("chat.r1", "chat.r2", "chat.r3") if ctx_rec is not None else ("chat.s1", "chat.s2", "chat.s3")
            with st.container(horizontal=True, gap="small", key="chat_suggest"):
                for k in keys:
                    if st.button(T(k), key=f"chat_suggest_{lang()}_{k}", type="secondary"):
                        question = T(k)
        typed = st.chat_input(T("chat.placeholder"), key="chat_input", max_chars=1000)
        question = typed or question
        st.caption(T("chat.hint"))
        if question:
            try:
                # the page and what it shows (a Learn page's disease) tell the assistant what the farmer sees
                where = {"page": current_page(),
                         "page_detail": st.query_params.get("d") if current_page() == "learn" else None}
                if guest:
                    answer = backend_chat.ask_stream(None, None, question, lang(), guest_history=messages,
                                                     context_record=ctx_rec, **where)
                else:
                    answer = backend_chat.ask_stream(uid(), None, question, lang(), context_id=ctx, **where)
            except detection.InvalidInput as e:
                live.error(str(e))
                return
            with live:
                with st.chat_message("user"):
                    st.markdown(question)
                with st.chat_message("assistant", avatar=":material/eco:"):
                    reply = stream_answer(answer, T("chat.thinking"))
            if guest:
                messages += [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
            st.rerun()


def stream_answer(pieces, thinking_text):
    """Show 'thinking' until the first words arrive, then the answer as it is written."""
    box = st.empty()
    box.markdown(f"_{thinking_text}_")
    out = ""
    for piece in pieces:
        out += piece
        box.markdown(out + " ▌")
    box.markdown(out)
    return out


# --------------------------------------------------------------------------- app
st.set_page_config(page_title="UGAO · Plant Disease Detection", page_icon="🌿", layout="wide",
                   initial_sidebar_state="collapsed")

# Real pages with their own address (/detect, /history, /result?id=5, /learn?d=...), so the browser's
# Back and Forward buttons, refresh and bookmarks all work. Our own header replaces Streamlit's menu.
PAGES = {"home": page_home, "detect": page_detect, "result": page_result, "history": page_history,
         "farms": page_farms, "learn": page_learn, "about": page_about, "login": page_login,
         "account": page_account}
PAGE_OBJECTS = {name: st.Page(fn, title="UGAO", url_path=name, default=(name == "home"))
                for name, fn in PAGES.items()}
_current = st.navigation(list(PAGE_OBJECTS.values()), position="hidden")
st.session_state.page = next((n for n, p in PAGE_OBJECTS.items() if p.url_path == _current.url_path), "home")
st.session_state.setdefault("upload_nonce", 0)

# keep the address tidy: drop settings that belong to another page (e.g. after Back from a result)
_own = {"result": {"id", "from", "guest"}, "learn": {"d"}, "login": {"mode", "next"}}.get(st.session_state.page, set())
for _k in ({"id", "from", "d", "guest", "mode", "next"} - _own) & set(st.query_params.keys()):
    del st.query_params[_k]

restore_login()

# language: the address (?lang=) wins, so Back/Forward and shared links keep their language
_requested_lang = st.query_params.get("lang")
if _requested_lang in LANGUAGES:
    st.session_state.lang = _requested_lang
elif not st.session_state.get("lang"):
    st.session_state.lang = "en"

# a page change asked for by a button callback (see goto)
_pending = st.session_state.pop("_goto", None)
if _pending:
    navigate(_pending[0], **_pending[1])

render_css()
render_cookie_script()
render_nav()
# Each page lives in its own keyed container. When the page changes, Streamlit replaces the whole old
# container at once, so no leftover pieces of the previous page flash up while the new one loads.
_page = st.session_state.page
_view = {"result": st.query_params.get("id") or st.query_params.get("guest") and "guest",
         "learn": st.query_params.get("d")}.get(_page)
with st.container(key=f"page_{_page}_{slug(str(_view))}" if _view else f"page_{_page}"):
    _current.run()
render_chat_widget()
