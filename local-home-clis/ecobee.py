#!/usr/bin/env python3
"""ecobee.py — keyless Auth0 web-login + OAuth2 refresh CLI for ecobee thermostats.

ecobee closed its developer API key program in March 2024. This CLI implements
the keyless Auth0 Universal Login (OAuth2 + PKCE S256) flow and OAuth2 refresh
token lifecycle using only the Python 3.10+ standard library.

Credentials are loaded from environment variables or a 0600 JSON file
(~/.config/local-home-clis/ecobee.json by default, overridable via --creds or
ECOBEE_CREDS):
  ECOBEE_USERNAME       ecobee account email (needed for `login`)
  ECOBEE_PASSWORD       ecobee account password (needed for `login`)
  ECOBEE_REFRESH_TOKEN  durable OAuth2 refresh token (saved on `login`)
  ECOBEE_TOKEN_CACHE    optional path to 0600 access-token cache JSON
  ECOBEE_OFF_LIMITS     optional comma-separated thermostat IDs or names
                        protected from write commands (`set` / `resume`)

API temperatures are integer tenths of °F (e.g. 715 -> 71.5°F).

Usage:
  ecobee.py now | list               all thermostats: temp, humidity, mode, setpoints (default)
  ecobee.py device <name-or-id>      one thermostat, full detail + remote sensors
  ecobee.py sensors                  all remote sensors: temp + occupancy
  ecobee.py login [--mfa <code>]     web login; saves refresh_token to 0600 config
  ecobee.py set <name> mode <HEAT|COOL|AUTO|OFF|AUXHEAT>
  ecobee.py set <name> heat <°F> | cool <°F>      hold one setpoint (other held at current)
  ecobee.py set <name> hold <heat°F> <cool°F>     hold both setpoints
  ecobee.py set <name> climate <home|away|sleep>  hold a comfort setting
  ecobee.py resume <name> [--all]                 resume scheduled program (clear hold)
  Flags: --hours N · --indefinite · --creds <path> · --off-limits <id,name> · --json
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.cookiejar
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import cred_store

AUTH_BASE = "https://auth.ecobee.com"
API_BASE = "https://api.ecobee.com"
API_VERSION = "1"
WEB_CLIENT_ID = "183eORFPlXyz9BbDZwqexHPBQoVjgadh"
REDIRECT_URI = "https://www.ecobee.com/home/authCallback"
AUDIENCE = "https://prod.ecobee.com/api/v1"
WEB_SCOPE = "openid offline_access smartWrite piiWrite piiRead smartRead deleteGrants"
OAUTH_TOKEN_URL = f"{AUTH_BASE}/oauth/token"
MFA_OTP_PATH = "/u/mfa-otp-challenge"
MFA_SMS_PATH = "/u/mfa-sms-challenge"
TIMEOUT = 30

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
REDIRECT_CODES = (301, 302, 303, 307, 308)

ENV_MAP = {
    "username": "ECOBEE_USERNAME",
    "password": "ECOBEE_PASSWORD",
    "refresh_token": "ECOBEE_REFRESH_TOKEN",
}

HVAC_MODES = {
    "HEAT": "heat",
    "COOL": "cool",
    "AUTO": "auto",
    "OFF": "off",
    "AUXHEAT": "auxHeatOnly",
    "AUXHEATONLY": "auxHeatOnly",
}
CLIMATES = {"home", "away", "sleep"}


def tenths_f(v: Any) -> float | None:
    """Convert ecobee tenths-of-°F integers to float °F."""
    return None if v in (None, "") else round(v / 10.0, 1)


def token_cache_path(override: str | Path | None = None) -> Path:
    if override:
        return Path(override).expanduser()
    env = os.environ.get("ECOBEE_TOKEN_CACHE")
    if env:
        return Path(env).expanduser()
    return cred_store.cache_dir() / "ecobee_tokens.json"


# ---------- credentials & off-limits ----------

def load_creds(creds_path: str | Path | None = None) -> dict[str, str]:
    return cred_store.load_creds(
        "ecobee", ENV_MAP, creds_path=creds_path, env_file_var="ECOBEE_CREDS"
    )


def load_off_limits(
    creds_path: str | Path | None = None,
    extra: list[str] | None = None,
) -> set[str]:
    """Return lowercased thermostat IDs/names blocked from write commands."""
    blocked: set[str] = set()
    cfg = cred_store.load_config_file(
        "ecobee", creds_path=creds_path, env_file_var="ECOBEE_CREDS"
    )
    raw_cfg = cfg.get("off_limits", [])
    if isinstance(raw_cfg, str):
        raw_cfg = [x.strip() for x in raw_cfg.split(",") if x.strip()]
    if isinstance(raw_cfg, list):
        for item in raw_cfg:
            if str(item).strip():
                blocked.add(str(item).strip().lower())

    env_val = os.environ.get("ECOBEE_OFF_LIMITS", "")
    for item in env_val.split(","):
        if item.strip():
            blocked.add(item.strip().lower())

    for entry in extra or []:
        for item in entry.split(","):
            if item.strip():
                blocked.add(item.strip().lower())

    return blocked


def need(creds: dict[str, str], *keys: str) -> None:
    miss = [k for k in keys if not creds.get(k)]
    if miss:
        sys.exit(
            f"missing credential(s): {', '.join(miss)} — set ECOBEE_* env vars "
            f"or store them in {cred_store.default_creds_path('ecobee')} (mode 0600)."
        )


# ---------- low-level http (shared cookie jar) ----------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # surface 3xx as HTTPError so we inspect Location directly


def _make_openers():
    jar = http.cookiejar.CookieJar()
    follow = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    noredir = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(jar), _NoRedirect
    )
    return jar, follow, noredir


def _send(opener, method: str, url: str, data=None, follow: bool = False):
    """Return (status, final_url, location). location is absolute or None."""
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={
            "User-Agent": UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    try:
        resp = opener.open(req, timeout=TIMEOUT)
        return resp.status, resp.geturl(), None
    except urllib.error.HTTPError as e:
        if not follow and e.code in REDIRECT_CODES:
            loc = e.headers.get("Location", "")
            return e.code, url, urllib.parse.urljoin(url, loc)
        raise


def _resolve_redirect_chain(noredir, url: str, status: int, location: str | None) -> str:
    """Follow redirects within auth.ecobee.com; return first external Location."""
    for _ in range(10):
        if status not in REDIRECT_CODES or not location:
            return url
        if not location.startswith(AUTH_BASE):
            return location
        status, url, location = _send(noredir, "GET", location, follow=False)
    sys.exit("ecobee Auth0 redirect chain exceeded 10 hops; login flow may have changed.")


def _state_from_url(url: str) -> str:
    m = re.search(r"[?&]state=([^&]+)", url)
    return m.group(1) if m else ""


def _code_from_url(url: str) -> str | None:
    m = re.search(r"[?&]code=([^&]+)", url)
    return m.group(1) if m else None


# ---------- web login (OAuth2 + PKCE through Auth0 Universal Login) ----------

def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def web_login(creds: dict[str, str], mfa_code: str | None = None) -> dict[str, Any]:
    """Run keyless Auth0 web login and exchange the authorization code for tokens."""
    need(creds, "username", "password")
    user, pw = creds["username"], creds["password"]
    verifier, challenge = _pkce_pair()
    _, follow, noredir = _make_openers()

    authorize = f"{AUTH_BASE}/authorize?" + urllib.parse.urlencode(
        {
            "response_type": "code",
            "client_id": WEB_CLIENT_ID,
            "redirect_uri": REDIRECT_URI,
            "audience": AUDIENCE,
            "scope": WEB_SCOPE,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
    )
    _, identifier_url, _ = _send(follow, "GET", authorize, follow=True)
    if "/u/login/identifier" not in identifier_url:
        sys.exit(
            f"ecobee Auth0 did not reach the identifier step (landed at "
            f"{identifier_url}); login URL may have changed."
        )

    _, password_url, _ = _send(
        follow,
        "POST",
        identifier_url,
        {"state": _state_from_url(identifier_url), "username": user},
        follow=True,
    )
    if "/u/login/password" not in password_url:
        sys.exit(f"ecobee did not accept the username (landed at {password_url}).")

    status, _, location = _send(
        noredir,
        "POST",
        password_url,
        {"state": _state_from_url(password_url), "username": user, "password": pw},
        follow=False,
    )
    landed = _resolve_redirect_chain(noredir, password_url, status, location)

    if MFA_OTP_PATH in landed or MFA_SMS_PATH in landed:
        if not mfa_code:
            kind = "TOTP/authenticator" if MFA_OTP_PATH in landed else "SMS"
            sys.exit(
                f"MFA required ({kind}). Re-run: ecobee.py login --mfa <6-digit code>"
            )
        status, _, location = _send(
            noredir,
            "POST",
            landed,
            {"state": _state_from_url(landed), "code": mfa_code},
            follow=False,
        )
        if status == 400:
            sys.exit("The MFA code was not accepted by ecobee.")
        landed = _resolve_redirect_chain(noredir, landed, status, location)
        if MFA_OTP_PATH in landed or MFA_SMS_PATH in landed:
            sys.exit("The MFA code was not accepted by ecobee.")
    elif "/u/mfa-" in landed:
        sys.exit(
            f"ecobee account uses an unsupported MFA challenge (only TOTP/SMS): {landed}"
        )
    elif "/u/login/password" in landed:
        sys.exit("ecobee rejected the password.")

    code = _code_from_url(landed)
    if not code:
        sys.exit(f"Unexpected response after login (landed at {landed}).")

    return _exchange_code(code, verifier)


def _post_token(data: dict[str, str]) -> dict[str, Any]:
    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(
        OAUTH_TOKEN_URL,
        data=body,
        method="POST",
        headers={
            "User-Agent": UA,
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _exchange_code(code: str, verifier: str) -> dict[str, Any]:
    payload = _post_token(
        {
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": verifier,
            "client_id": WEB_CLIENT_ID,
            "redirect_uri": REDIRECT_URI,
        }
    )
    if "access_token" not in payload:
        sys.exit(f"Token exchange missing access_token: {payload}")
    if "refresh_token" not in payload:
        sys.exit("Token exchange returned no refresh_token (offline_access not granted).")
    return payload


def _refresh(refresh_token: str) -> dict[str, Any]:
    try:
        return _post_token(
            {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": WEB_CLIENT_ID,
            }
        )
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read()).get("error", "")
        except Exception:
            pass
        finally:
            e.close()
        if e.code == 400 and detail == "invalid_grant":
            sys.exit(
                "ecobee refresh_token rejected (invalid_grant) — re-run "
                "`ecobee.py login` (add --mfa <code> if your account uses MFA)."
            )
        raise


# ---------- access-token cache (atomic + locked) ----------

def _token_is_fresh(tok: dict[str, Any] | None) -> bool:
    return bool(tok and tok.get("access_token") and tok.get("exp", 0) > time.time() + 60)


def access_token(
    creds: dict[str, str],
    cache_path: str | Path | None = None,
    creds_path: str | Path | None = None,
    force: bool = False,
) -> str:
    """Return a valid access_token, refreshing atomically under a file lock."""
    cpath = token_cache_path(cache_path)

    def _do_refresh(latest: dict[str, Any] | None) -> dict[str, Any]:
        rt = (latest or {}).get("refresh_token") or creds.get("refresh_token")
        if not rt:
            sys.exit(
                "no refresh_token available — run `ecobee.py login` first or set "
                "ECOBEE_REFRESH_TOKEN."
            )
        payload = _refresh(rt)
        new_rt = payload.get("refresh_token", rt)
        if new_rt != rt and creds_path is not None:
            try:
                cred_store.save_creds(
                    "ecobee",
                    {"refresh_token": new_rt},
                    creds_path=creds_path,
                    env_file_var="ECOBEE_CREDS",
                )
            except OSError:
                pass
        return {
            "access_token": payload["access_token"],
            "refresh_token": new_rt,
            "exp": time.time() + payload.get("expires_in", 3500),
        }

    tok = cred_store.rotate_token(
        cpath,
        is_fresh=_token_is_fresh,
        refresh_fn=_do_refresh,
        force=force,
    )
    return tok["access_token"]


# ---------- thermostat reads ----------

SELECTION = {
    "selection": {
        "selectionType": "registered",
        "includeRuntime": "true",
        "includeSensors": "true",
        "includeProgram": "true",
        "includeEquipmentStatus": "true",
        "includeEvents": "true",
        "includeSettings": "true",
        "includeLocation": "true",
        "includeWeather": "true",
    }
}


def _get_thermostats(token: str) -> list[dict[str, Any]]:
    url = f"{API_BASE}/{API_VERSION}/thermostat?" + urllib.parse.urlencode(
        {"json": json.dumps(SELECTION)}
    )
    req = urllib.request.Request(
        url,
        method="GET",
        headers={
            "Content-Type": "application/json;charset=UTF-8",
            "Authorization": f"Bearer {token}",
        },
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read().decode("utf-8", "replace")).get("thermostatList", [])


def fetch_thermostats(
    creds: dict[str, str],
    cache_path: str | Path | None = None,
    creds_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch thermostats; on ecobee status code 14 (expired token), refresh once and retry."""
    token = access_token(creds, cache_path=cache_path, creds_path=creds_path)
    try:
        return _get_thermostats(token)
    except urllib.error.HTTPError as e:
        if e.code == 500:
            try:
                code = json.loads(e.read()).get("status", {}).get("code")
            except Exception:
                code = None
            finally:
                e.close()
            if code in (1, 16):
                sys.exit("ecobee tokens invalid — re-run `ecobee.py login`.")
            if code == 14:
                token = access_token(
                    creds, cache_path=cache_path, creds_path=creds_path, force=True
                )
                return _get_thermostats(token)
        raise


def _weather(t: dict[str, Any]) -> dict[str, Any]:
    fc = (t.get("weather") or {}).get("forecasts") or []
    if not fc:
        return {}
    f = fc[0]
    return {
        "outdoor_f": tenths_f(f.get("temperature")),
        "outdoor_cond": f.get("condition"),
        "outdoor_humidity": f.get("relativeHumidity"),
        "dewpoint_f": tenths_f(f.get("dewpoint")),
        "high_f": tenths_f(f.get("tempHigh")),
        "low_f": tenths_f(f.get("tempLow")),
    }


def _air_quality(rt: dict[str, Any]) -> dict[str, Any] | None:
    """Air quality metrics on ecobee models equipped with an indoor AQ sensor.

    Note: ecobee's `actualCO2` is eCO2 — an estimate derived from the VOC sensor,
    not a direct NDIR CO2 measurement. It is labelled as an estimate so VOC spikes
    (cooking, cleaners, off-gassing) are not mistaken for measured CO2.
    """
    co2 = rt.get("actualCO2")
    voc = rt.get("actualVOC")
    have_co2 = isinstance(co2, int) and co2 > 0
    have_voc = isinstance(voc, int) and voc > 0
    if not (have_co2 or have_voc):
        return None
    return {
        "co2_ppm": co2 if have_co2 else None,
        "voc_ppb": voc if have_voc else None,
        "score": rt.get("actualAQScore"),
        "accuracy": rt.get("actualAQAccuracy"),
    }


def _hold(t: dict[str, Any]) -> dict[str, Any] | None:
    for e in t.get("events", []):
        if e.get("running") and e.get("type") in (
            "hold",
            "vacation",
            "quickSave",
            "today",
            "autoHome",
            "autoAway",
        ):
            return {
                "type": e.get("type"),
                "cool_f": tenths_f(e.get("coolHoldTemp")),
                "heat_f": tenths_f(e.get("heatHoldTemp")),
                "climate": e.get("holdClimateRef") or None,
                "end_date": e.get("endDate"),
                "end_time": e.get("endTime"),
            }
    return None


def eco2_label(ppm: int | None) -> str:
    if ppm is None:
        return ""
    if ppm < 800:
        return "est. low"
    if ppm < 1200:
        return "est. moderate"
    return "est. high (check VOCs, not measured CO2)"


def parse_sensors(t: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for s in t.get("remoteSensors", []):
        cap = {c.get("type"): c.get("value") for c in s.get("capability", [])}
        temp = cap.get("temperature")
        out.append(
            {
                "name": s.get("name"),
                "type": s.get("type"),
                "temp_f": tenths_f(int(temp))
                if temp not in (None, "", "unknown")
                else None,
                "occupancy": {"true": "occupied", "false": "empty"}.get(
                    cap.get("occupancy")
                ),
                "humidity": cap.get("humidity"),
            }
        )
    return out


def parse_thermostat(t: dict[str, Any]) -> dict[str, Any]:
    rt = t.get("runtime", {})
    settings = t.get("settings", {})
    w = _weather(t)
    return {
        "id": t.get("identifier"),
        "name": t.get("name") or t.get("identifier"),
        "model": t.get("modelNumber"),
        "connected": rt.get("connected"),
        "temp_f": tenths_f(rt.get("actualTemperature")),
        "humidity": rt.get("actualHumidity"),
        "mode": settings.get("hvacMode"),
        "running": t.get("equipmentStatus") or "idle",
        "heat_sp_f": tenths_f(rt.get("desiredHeat")),
        "cool_sp_f": tenths_f(rt.get("desiredCool")),
        "fan": rt.get("desiredFanMode"),
        "desired_humidity": rt.get("desiredHumidity"),
        "air": _air_quality(rt),
        "hold": _hold(t),
        "outdoor_f": w.get("outdoor_f"),
        "outdoor_cond": w.get("outdoor_cond"),
        "outdoor_humidity": w.get("outdoor_humidity"),
        "dewpoint_f": w.get("dewpoint_f"),
        "high_f": w.get("high_f"),
        "low_f": w.get("low_f"),
        "sensors": parse_sensors(t),
    }


def render(t: dict[str, Any]) -> str:
    sp = []
    if t["heat_sp_f"] is not None:
        sp.append(f"heat→{t['heat_sp_f']}°F")
    if t["cool_sp_f"] is not None:
        sp.append(f"cool→{t['cool_sp_f']}°F")
    off = "" if t["connected"] in (True, None) else "  [offline]"
    out = ""
    if t.get("outdoor_f") is not None:
        out = f"  ·  outdoor {t['outdoor_f']}°F" + (
            f" {t['outdoor_cond']}" if t.get("outdoor_cond") else ""
        )
    return (
        f"  {t['name']:18} {str(t['temp_f']) + '°F':>7}  {str(t['humidity']) + '%':>4}  "
        f"mode={t['mode'] or '?':6} running={t['running']:14} {' '.join(sp)}{off}{out}"
    )


def render_extra(t: dict[str, Any]) -> str:
    lines = []
    a = t.get("air")
    if a:
        parts = []
        if a.get("co2_ppm") is not None:
            parts.append(f"eCO2 ~{a['co2_ppm']} ({eco2_label(a['co2_ppm'])})")
        if a.get("voc_ppb") is not None:
            parts.append(f"VOC {a['voc_ppb']} ppb")
        if a.get("score") is not None:
            parts.append(f"AQ score {a['score']}")
        if parts:
            lines.append(
                "      air:   "
                + "  ·  ".join(parts)
                + "   [VOC-derived eCO2 estimate]"
            )
    h = t.get("hold")
    if h:
        when = f"until {h['end_time'][:5]}" if h.get("end_time") else "active"
        if h.get("cool_f") is not None and h.get("cool_f") == h.get("heat_f"):
            temp = f"{h['cool_f']}°F"
        else:
            temp = f"heat {h.get('heat_f')} / cool {h.get('cool_f')}°F"
        lines.append(
            f"      hold:  {temp} {when}"
            + (f" ({h['climate']})" if h.get("climate") else "")
        )
    sensors = sorted(t.get("sensors", []), key=lambda s: s.get("type") == "thermostat")
    rooms = "  ·  ".join(
        f"{s['name']} {s['temp_f']}°F"
        + (f" [{s['occupancy']}]" if s.get("occupancy") else "")
        for s in sensors
        if s.get("temp_f") is not None
    )
    if rooms:
        lines.append("      rooms: " + rooms)
    od = []
    if t.get("outdoor_humidity") is not None:
        od.append(f"{t['outdoor_humidity']}% RH")
    if t.get("dewpoint_f") is not None:
        od.append(f"dew {t['dewpoint_f']}°F")
    if t.get("high_f") is not None and t.get("low_f") is not None:
        od.append(f"today {t['low_f']}–{t['high_f']}°F")
    if od:
        lines.append("      out:   " + "  ·  ".join(od))
    return "\n".join(lines)


# ---------- control (writes) ----------

def _sel(identifier: str) -> dict[str, str]:
    return {"selectionType": "thermostats", "selectionMatch": identifier}


def resolve(
    creds: dict[str, str],
    name: str,
    off_limits: set[str] | None = None,
    cache_path: str | Path | None = None,
    creds_path: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve name-or-id to a single thermostat and enforce off-limits write guard."""
    thermos = [
        parse_thermostat(t)
        for t in fetch_thermostats(creds, cache_path=cache_path, creds_path=creds_path)
    ]
    want = name.lower()
    hit = [
        t
        for t in thermos
        if want == (t["id"] or "").lower() or want in (t["name"] or "").lower()
    ]
    if not hit:
        sys.exit(
            f"no thermostat matching '{name}'. Available: "
            + ", ".join(t["name"] for t in thermos)
        )
    if len(hit) > 1:
        sys.exit(
            f"'{name}' matches multiple thermostats ("
            + ", ".join(t["name"] for t in hit)
            + ") — be more specific."
        )
    t = hit[0]
    blocked = off_limits or set()
    if (
        (t["id"] or "").strip().lower() in blocked
        or (t["name"] or "").strip().lower() in blocked
    ):
        sys.exit(
            f"REFUSED: '{t['name']}' ({t['id']}) is off-limits for control. "
            "Reads are allowed; writes are blocked by off-limits policy."
        )
    return t


def build_set_payload(
    thermo: dict[str, Any],
    kind: str,
    values: list[str],
    hold_type: str = "nextTransition",
    hold_hours: int | None = None,
) -> tuple[dict[str, Any], str]:
    """Construct an ecobee POST /thermostat payload for mode or hold commands."""
    ident = thermo["id"]
    kind = kind.lower()

    if kind == "mode":
        if not values:
            sys.exit("mode: HEAT | COOL | AUTO | OFF | AUXHEAT")
        m = HVAC_MODES.get(values[0].upper())
        if not m:
            sys.exit("mode: HEAT | COOL | AUTO | OFF | AUXHEAT")
        return (
            {"selection": _sel(ident), "thermostat": {"settings": {"hvacMode": m}}},
            f"mode → {m}",
        )

    htype = "holdHours" if hold_hours else hold_type
    if kind == "climate":
        if not values or values[0].lower() not in CLIMATES:
            sys.exit("climate: home | away | sleep")
        clim = values[0].lower()
        params: dict[str, Any] = {"holdType": htype, "holdClimateRef": clim}
        desc = f"climate → {clim}"
    else:
        heat, cool = thermo["heat_sp_f"], thermo["cool_sp_f"]
        if kind == "heat":
            if not values:
                sys.exit("heat: ecobee.py set <name> heat <°F>")
            heat = float(values[0])
        elif kind == "cool":
            if not values:
                sys.exit("cool: ecobee.py set <name> cool <°F>")
            cool = float(values[0])
        elif kind == "hold":
            if len(values) < 2:
                sys.exit("hold: ecobee.py set <name> hold <heat°F> <cool°F>")
            heat, cool = float(values[0]), float(values[1])
        else:
            sys.exit(f"set: unknown '{kind}' — use mode | heat | cool | hold | climate")
        if heat is None or cool is None:
            sys.exit(
                "both heat and cool setpoints are needed; current setpoint is not "
                "readable — pass both with `set <name> hold <heat°F> <cool°F>`."
            )
        params = {
            "holdType": htype,
            "heatHoldTemp": int(round(heat * 10)),
            "coolHoldTemp": int(round(cool * 10)),
        }
        desc = f"hold heat→{heat}°F cool→{cool}°F"

    if htype == "holdHours":
        params["holdHours"] = str(hold_hours)

    tail = {
        "nextTransition": " (until next scheduled change)",
        "indefinite": " (indefinite)",
        "holdHours": f" (for {hold_hours}h)",
    }.get(htype, "")
    return (
        {
            "selection": _sel(ident),
            "functions": [{"type": "setHold", "params": params}],
        },
        f"{desc}{tail}",
    )


def build_resume_payload(thermo: dict[str, Any], resume_all: bool = False) -> dict[str, Any]:
    return {
        "selection": _sel(thermo["id"]),
        "functions": [{"type": "resumeProgram", "params": {"resumeAll": resume_all}}],
    }


def _post_thermostat(token: str, body: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{API_BASE}/{API_VERSION}/thermostat",
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json;charset=UTF-8",
            "Authorization": f"Bearer {token}",
        },
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def write_thermostat(
    creds: dict[str, str],
    body: dict[str, Any],
    cache_path: str | Path | None = None,
    creds_path: str | Path | None = None,
) -> dict[str, Any]:
    """POST a thermostat update; refresh once on expired token (code 14)."""
    try:
        resp = _post_thermostat(
            access_token(creds, cache_path=cache_path, creds_path=creds_path), body
        )
    except urllib.error.HTTPError as e:
        if e.code != 500:
            raise
        try:
            code = json.loads(e.read()).get("status", {}).get("code")
        except Exception:
            code = None
        finally:
            e.close()
        if code in (1, 16):
            sys.exit("ecobee tokens invalid — re-run `ecobee.py login`.")
        if code != 14:
            raise
        resp = _post_thermostat(
            access_token(
                creds, cache_path=cache_path, creds_path=creds_path, force=True
            ),
            body,
        )
    st = resp.get("status", {})
    if st.get("code") != 0:
        sys.exit(f"ecobee write rejected: status {st.get('code')}: {st.get('message')}")
    return resp


def cmd_set(
    creds: dict[str, str],
    args: list[str],
    hold_type: str,
    hold_hours: int | None,
    off_limits: set[str],
    cache_path: str | Path | None = None,
    creds_path: str | Path | None = None,
) -> None:
    if len(args) < 3:
        sys.exit(
            "set: ecobee.py set <name> mode <m> | heat <°F> | cool <°F> | "
            "hold <h°F> <c°F> | climate <home|away|sleep>"
        )
    name, kind, values = args[0], args[1], args[2:]
    t = resolve(
        creds, name, off_limits=off_limits, cache_path=cache_path, creds_path=creds_path
    )
    payload, desc = build_set_payload(t, kind, values, hold_type, hold_hours)
    write_thermostat(creds, payload, cache_path=cache_path, creds_path=creds_path)
    print(f"OK: {t['name']} {desc}")


def cmd_resume(
    creds: dict[str, str],
    args: list[str],
    resume_all: bool,
    off_limits: set[str],
    cache_path: str | Path | None = None,
    creds_path: str | Path | None = None,
) -> None:
    if not args:
        sys.exit("resume: ecobee.py resume <name> [--all]")
    t = resolve(
        creds,
        args[0],
        off_limits=off_limits,
        cache_path=cache_path,
        creds_path=creds_path,
    )
    write_thermostat(
        creds,
        build_resume_payload(t, resume_all),
        cache_path=cache_path,
        creds_path=creds_path,
    )
    print(
        f"OK: {t['name']} resumed scheduled program"
        + (" (all holds cleared)" if resume_all else "")
    )


def cmd_login(
    creds: dict[str, str],
    mfa_code: str | None,
    cache_path: str | Path | None = None,
    creds_path: str | Path | None = None,
    no_save: bool = False,
) -> None:
    payload = web_login(creds, mfa_code=mfa_code)
    rt = payload["refresh_token"]
    cpath = token_cache_path(cache_path)
    cred_store.write_json_atomic(
        cpath,
        {
            "access_token": payload["access_token"],
            "refresh_token": rt,
            "exp": time.time() + payload.get("expires_in", 3500),
        },
        mode=0o600,
    )
    if not no_save:
        saved = cred_store.save_creds(
            "ecobee",
            {"refresh_token": rt},
            creds_path=creds_path,
            env_file_var="ECOBEE_CREDS",
            mode=0o600,
        )
        print(f"Login OK. Saved refresh_token to {saved} (mode 0600).")
    else:
        print("Login OK. Refresh token not saved (--no-save).")
    print(
        f"(access_token expires in {payload.get('expires_in')}s; "
        f"token cache written to {cpath})"
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="ecobee thermostat CLI (keyless Auth0 web-login + OAuth2 refresh)."
    )
    p.add_argument(
        "command",
        nargs="?",
        default="now",
        choices=["now", "list", "device", "sensors", "login", "set", "resume"],
    )
    p.add_argument("args", nargs="*")
    p.add_argument("--creds", help="path to 0600 ecobee credentials JSON file")
    p.add_argument("--token-cache", help="path to 0600 access-token cache JSON file")
    p.add_argument(
        "--off-limits",
        action="append",
        help="thermostat ID or name to block from write commands (repeatable)",
    )
    p.add_argument("--mfa", help="6-digit MFA code for `login`")
    p.add_argument("--no-save", action="store_true", help="login: do not write refresh_token to creds file")
    p.add_argument("--hours", type=int, help="hold for N hours (set commands)")
    p.add_argument("--indefinite", action="store_true", help="hold until resumed")
    p.add_argument("--all", action="store_true", help="resume: clear all stacked holds")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()

    creds = load_creds(a.creds)
    off_limits = load_off_limits(a.creds, a.off_limits)

    try:
        if a.command == "login":
            cmd_login(
                creds,
                a.mfa,
                cache_path=a.token_cache,
                creds_path=a.creds,
                no_save=a.no_save,
            )
            return
        if a.command == "set":
            cmd_set(
                creds,
                a.args,
                "indefinite" if a.indefinite else "nextTransition",
                a.hours,
                off_limits=off_limits,
                cache_path=a.token_cache,
                creds_path=a.creds,
            )
            return
        if a.command == "resume":
            cmd_resume(
                creds,
                a.args,
                a.all,
                off_limits=off_limits,
                cache_path=a.token_cache,
                creds_path=a.creds,
            )
            return

        thermos = [
            parse_thermostat(t)
            for t in fetch_thermostats(
                creds, cache_path=a.token_cache, creds_path=a.creds
            )
        ]

        if a.command == "sensors":
            rows = [(t["name"], s) for t in thermos for s in t["sensors"]]
            if a.json:
                print(json.dumps([{"thermostat": n, **s} for n, s in rows], indent=2))
            else:
                print(f"ecobee remote sensors ({len(rows)}):")
                for n, s in rows:
                    occ = f" [{s['occupancy']}]" if s["occupancy"] else ""
                    print(f"  {s['name']:20} {str(s['temp_f']) + '°F':>7}{occ}")
        elif a.command == "device":
            want = a.args[0].lower() if a.args else None
            sel = [
                t
                for t in thermos
                if not want
                or want in t["name"].lower()
                or want == (t["id"] or "").lower()
            ]
            if a.json:
                print(json.dumps(sel, indent=2))
            else:
                for t in sel:
                    print(render(t))
                    ex = render_extra(t)
                    if ex:
                        print(ex)
        else:
            if a.json:
                print(json.dumps(thermos, indent=2))
            else:
                print(f"ecobee thermostats ({len(thermos)}):")
                for t in thermos:
                    print(render(t))
                    if a.command == "now":
                        ex = render_extra(t)
                        if ex:
                            print(ex)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        sys.exit(f"ecobee API HTTP {e.code}: {body[:400]}")
    except urllib.error.URLError as e:
        sys.exit(f"network error reaching ecobee: {e}")


if __name__ == "__main__":
    main()
