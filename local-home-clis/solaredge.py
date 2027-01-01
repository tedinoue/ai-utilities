#!/usr/bin/env python3
"""solaredge.py — SolarEdge Monitoring API V2 OAuth2 CLI with atomic token
rotation lock, disk response cache, and monthly credit budget guard.

Read-only: issues only GETs to monitoringapi.solaredge.com/v2 (plus OAuth2
token exchanges). Monitoring API V2 uses rotating OAuth2 refresh tokens: every
refresh invalidates the prior refresh token, so refreshes run under an exclusive
POSIX file lock (fcntl.flock) with double-checked locking and atomic 0600 disk
writes + fsync before returning.

Free-tier Monitoring API V2 grants 2,000 credits/month (1 credit per call, hard
cap). This CLI caches responses on disk (including permanent caching of closed
historical windows and overnight dark-hours reuse) and enforces a local monthly
credit ceiling so unattended jobs cannot accidentally exhaust the quota.

Credentials & config (env vars override ~/.config/local-home-clis/solaredge.json):
  SOLAREDGE_CLIENT_ID      OAuth2 app client ID
  SOLAREDGE_CLIENT_SECRET  OAuth2 app client secret
  SOLAREDGE_SITE_ID        SolarEdge site ID (or pass --site / --site-id)
  SOLAREDGE_TZ             Optional IANA timezone (default: local system TZ)
  SOLAREDGE_INSTALL_DATE   Optional YYYY-MM-DD for lifetime totals
  SOLAREDGE_REDIRECT_URI   Optional OAuth callback (default http://localhost:8765/callback)
  SOLAREDGE_CREDIT_LIMIT   Optional monthly credit budget (default 2000)

Pure Python 3.10+ stdlib.

Usage:
  solaredge.py now                  newest 15-min production sample (1 credit)
  solaredge.py overview             now / today / month / year / lifetime (default)
  solaredge.py details              system specs (peak kW, install date, status)
  solaredge.py energy [DAY|WEEK|MONTH|YEAR] [--start YYYY-MM-DD] [--end YYYY-MM-DD]
  solaredge.py power [--date YYYY-MM-DD]   15-min production power for a local day
  solaredge.py all                  overview + details
  solaredge.py status               token health + credits used this month (0 credits)
  solaredge.py login [--url CALLBACK_URL | --code CODE]   OAuth2 browser grant
  solaredge.py raw <path>           dump raw JSON of /v2/sites/<id>/<path>
  Flags: --site <id> · --creds <path> · --timeout <s> · --fresh · --json
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, time as dtime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import cred_store

BASE = "https://monitoringapi.solaredge.com/v2"
TOKEN_URL = BASE + "/oauth2/token"
AUTHORIZE_URL = "https://connect.solaredge.com/authorize"
DEFAULT_REDIRECT_URI = "http://localhost:8765/callback"
SCOPES = "SITE_DATA DEVICE_DATA"

DEFAULT_CREDIT_LIMIT = 2000
REFRESH_MARGIN_S = 300      # refresh when <5 min of access-token life remain
MAX_AGE_NOW_S = 14 * 60     # 15-min data: reuse answers this young
MAX_AGE_POWER_S = 25 * 60   # collector read cache window
FINAL_AFTER_S = 6 * 3600    # windows closed >=6 h ago are complete: cache forever
CACHE_MAX_ENTRIES = 200

ENV_MAP = {
    "client_id": "SOLAREDGE_CLIENT_ID",
    "client_secret": "SOLAREDGE_CLIENT_SECRET",
    "site_id": "SOLAREDGE_SITE_ID",
    "redirect_uri": "SOLAREDGE_REDIRECT_URI",
    "tz": "SOLAREDGE_TZ",
    "install_date": "SOLAREDGE_INSTALL_DATE",
    "credit_limit": "SOLAREDGE_CREDIT_LIMIT",
}


class NoGrant(RuntimeError):
    """No usable SolarEdge V2 OAuth2 grant on this machine."""


class CreditBudgetExceeded(RuntimeError):
    """Local monthly credit ceiling reached."""


# ---------- runtime paths & settings ----------

def token_path(override: str | Path | None = None) -> Path:
    if override:
        return Path(override).expanduser()
    env = os.environ.get("SOLAREDGE_TOKEN_PATH")
    if env:
        return Path(env).expanduser()
    return cred_store.cache_dir() / "solaredge_v2_tokens.json"


def cache_path(override: str | Path | None = None) -> Path:
    if override:
        return Path(override).expanduser()
    env = os.environ.get("SOLAREDGE_CACHE_PATH")
    if env:
        return Path(env).expanduser()
    return cred_store.cache_dir() / "solaredge_v2_cache.json"


def usage_path(override: str | Path | None = None) -> Path:
    if override:
        return Path(override).expanduser()
    env = os.environ.get("SOLAREDGE_USAGE_PATH")
    if env:
        return Path(env).expanduser()
    return cred_store.cache_dir() / "solaredge_v2_usage.json"


def app_creds(creds_path: str | Path | None = None) -> dict[str, str]:
    return cred_store.load_creds(
        "solaredge", ENV_MAP, creds_path=creds_path, env_file_var="SOLAREDGE_CREDS"
    )


def resolve_tz(creds: dict[str, str] | None = None) -> tzinfo:
    tz_name = (creds or {}).get("tz") or os.environ.get("SOLAREDGE_TZ")
    if tz_name:
        return ZoneInfo(tz_name)
    local_tz = datetime.now().astimezone().tzinfo
    return local_tz or timezone.utc


def resolve_credit_limit(creds: dict[str, str] | None = None) -> int:
    raw = (creds or {}).get("credit_limit") or os.environ.get("SOLAREDGE_CREDIT_LIMIT")
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_CREDIT_LIMIT


def resolve_site_id(
    cli_site: str | None = None,
    creds: dict[str, str] | None = None,
    tpath: Path | None = None,
) -> str:
    tok = cred_store.read_json(tpath or token_path()) or {}
    site = cli_site or (creds or {}).get("site_id") or tok.get("site_id")
    if not site:
        sys.exit(
            "missing SolarEdge site ID — pass --site-id <id>, set SOLAREDGE_SITE_ID, "
            f"or store site_id in {cred_store.default_creds_path('solaredge')}."
        )
    return str(site)


# ---------- OAuth2 rotating token lock ----------

def _token_is_fresh(t: dict[str, Any] | None) -> bool:
    return bool(
        t
        and t.get("access_token")
        and t.get("obtained_at", 0) + t.get("expires_in", 0) - REFRESH_MARGIN_S
        > time.time()
    )


def _token_request(body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        TOKEN_URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _build_token_record(d: dict[str, Any], site_id: str | None) -> dict[str, Any]:
    return {
        "access_token": d["access_token"],
        "refresh_token": d["refresh_token"],
        "expires_in": d.get("expires_in", 7200),
        "token_type": d.get("token_type", "bearer"),
        "obtained_at": int(time.time()),
        "site_id": site_id,
    }


def access_token(
    timeout: float = 20.0,
    force: bool = False,
    creds_path: str | Path | None = None,
    tpath: Path | None = None,
) -> str:
    """Return a valid access token, rotating atomically under an exclusive flock."""
    path = tpath or token_path()
    initial = cred_store.read_json(path)
    if not force and _token_is_fresh(initial):
        return initial["access_token"]
    if not isinstance(initial, dict) or not initial.get("refresh_token"):
        raise NoGrant(
            f"No SolarEdge V2 grant at {path}. Run: solaredge.py login"
        )

    def _do_refresh(latest: dict[str, Any] | None) -> dict[str, Any]:
        if not latest or not latest.get("refresh_token"):
            raise NoGrant(f"No refresh_token in {path}. Run: solaredge.py login")
        app = app_creds(creds_path)
        if not (app.get("client_id") and app.get("client_secret")):
            raise NoGrant(
                "Missing SolarEdge V2 client_id / client_secret — set "
                "SOLAREDGE_CLIENT_ID & SOLAREDGE_CLIENT_SECRET or store them in "
                f"{cred_store.default_creds_path('solaredge')}."
            )
        try:
            d = _token_request(
                {
                    "grant_type": "refresh_token",
                    "refresh_token": latest["refresh_token"],
                    "client_id": app["client_id"],
                    "client_secret": app["client_secret"],
                },
                timeout,
            )
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:200]
            raise NoGrant(
                f"SolarEdge refused token refresh (HTTP {e.code}: {body}). "
                "The grant may be expired, revoked, or rotated elsewhere. "
                "Run: solaredge.py login"
            ) from e
        return _build_token_record(d, latest.get("site_id") or app.get("site_id"))

    try:
        tok = cred_store.rotate_token(
            path,
            is_fresh=_token_is_fresh,
            refresh_fn=_do_refresh,
            force=force,
            mode=0o600,
        )
    except OSError as e:
        raise SystemExit(
            f"SOLAREDGE TOKEN PAIR ISSUED BUT FAILED TO SAVE TO {path} ({e}). "
            "The previous refresh token is now invalidated; fix disk permissions "
            "and re-run: solaredge.py login"
        ) from e
    return tok["access_token"]


# ---------- credit counter + disk cache ----------

def _current_month(tz: tzinfo) -> str:
    return datetime.now(tz).strftime("%Y-%m")


def read_usage(upath: Path | None = None, tz: tzinfo | None = None) -> tuple[str, int]:
    tz = tz or resolve_tz()
    month = _current_month(tz)
    u = cred_store.read_json(upath or usage_path()) or {}
    calls = int(u.get("calls", 0)) if u.get("month") == month else 0
    return month, calls


def _check_budget(limit: int, upath: Path | None = None, tz: tzinfo | None = None) -> None:
    month, calls = read_usage(upath=upath, tz=tz)
    if calls >= limit:
        raise CreditBudgetExceeded(
            f"SolarEdge monthly credit budget reached ({calls}/{limit} calls in {month}). "
            "Use cached reads or wait for the next billing cycle."
        )


def _count_call(limit: int, upath: Path | None = None, tz: tzinfo | None = None) -> int:
    tz = tz or resolve_tz()
    path = upath or usage_path()
    month = _current_month(tz)
    lock = path.parent / f"{path.name}.lock"
    with cred_store.file_lock(lock, mode=0o600):
        u = cred_store.read_json(path) or {}
        if u.get("month") != month:
            u = {"month": month, "calls": 0}
        u["calls"] = int(u.get("calls", 0)) + 1
        try:
            cred_store.write_json_atomic(path, u, mode=0o600)
        except OSError:
            pass
    warn_at = int(limit * 0.8)
    if u["calls"] >= warn_at:
        print(
            f"solaredge: WARNING {u['calls']}/{limit} credits used this calendar month "
            "(run `solaredge.py status`)",
            file=sys.stderr,
        )
    return u["calls"]


def _night_boundary(now: datetime, tz: tzinfo) -> datetime:
    """Most recent 20:30 local time: solar production is zero overnight."""
    b = datetime.combine(now.date(), dtime(20, 30), tz)
    return b if b <= now else b - timedelta(days=1)


def _cache_lookup(
    key: str,
    max_age_s: float,
    to_epoch: float | None,
    cpath: Path | None = None,
    tz: tzinfo | None = None,
    now_ts: float | None = None,
) -> Any:
    tz = tz or resolve_tz()
    c = cred_store.read_json(cpath or cache_path()) or {}
    e = c.get(key)
    if not isinstance(e, dict) or "at" not in e:
        return None
    ts = time.time() if now_ts is None else now_ts
    now = datetime.fromtimestamp(ts, tz)
    at = e["at"]
    if to_epoch is not None and at >= to_epoch + FINAL_AFTER_S:
        return e["body"]
    if ts - at <= max_age_s:
        return e["body"]
    mins = now.hour * 60 + now.minute
    if (mins >= 20 * 60 + 30 or mins < 5 * 60 + 30) and at >= _night_boundary(now, tz).timestamp():
        return e["body"]
    return None


def _cache_store(key: str, body: Any, cpath: Path | None = None, now_ts: float | None = None) -> None:
    path = cpath or cache_path()
    ts = time.time() if now_ts is None else now_ts
    lock = path.parent / f"{path.name}.lock"
    with cred_store.file_lock(lock, mode=0o600):
        c = cred_store.read_json(path) or {}
        c[key] = {"at": ts, "body": body}
        if len(c) > CACHE_MAX_ENTRIES:
            for k in sorted(c, key=lambda x: c[x]["at"])[: len(c) - CACHE_MAX_ENTRIES]:
                del c[k]
        try:
            cred_store.write_json_atomic(path, c, mode=0o600)
        except OSError:
            pass


# ---------- http ----------

def _http_error(e: urllib.error.HTTPError) -> str:
    body = e.read().decode("utf-8", "replace")[:300]
    if e.code == 429:
        rem = e.headers.get("x-ratelimit-remaining-minute")
        if rem == "0":
            return (
                "SolarEdge 429 — per-minute rate limit; retry after "
                f"{e.headers.get('retry-after', '?')}s."
            )
        return (
            "SolarEdge 429 — monthly credit limit reached (Free tier: 2,000 calls/month). "
            + body
        )
    if e.code == 403:
        return f"SolarEdge 403 — grant lacks site/scope or requires a higher tier. {body}"
    if e.code == 401:
        return f"SolarEdge 401 after refresh — grant revoked? Run: solaredge.py login. {body}"
    return f"SolarEdge HTTP {e.code}: {body}"


def get(
    path: str,
    token: str | None = None,
    timeout: float = 20.0,
    max_age: float = MAX_AGE_NOW_S,
    to_epoch: float | None = None,
    fresh: bool = False,
    *,
    creds_path: str | Path | None = None,
    tpath: Path | None = None,
    cpath: Path | None = None,
    upath: Path | None = None,
    tz: tzinfo | None = None,
    credit_limit: int = DEFAULT_CREDIT_LIMIT,
    **params: Any,
) -> Any:
    """GET /v2<path> with disk caching and monthly credit budget enforcement."""
    tz = tz or resolve_tz()
    qs = urllib.parse.urlencode(sorted(params.items()))
    key = f"{path}?{qs}"
    if not fresh:
        hit = _cache_lookup(key, max_age, to_epoch, cpath=cpath, tz=tz)
        if hit is not None:
            return hit

    _check_budget(credit_limit, upath=upath, tz=tz)
    tok = token or access_token(timeout=timeout, creds_path=creds_path, tpath=tpath)
    refreshed = waited = False
    while True:
        req = urllib.request.Request(
            f"{BASE}{path}?{qs}" if qs else f"{BASE}{path}",
            headers={"Authorization": f"Bearer {tok}", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = json.loads(r.read().decode("utf-8", "replace"))
            _count_call(credit_limit, upath=upath, tz=tz)
            _cache_store(key, body, cpath=cpath)
            return body
        except urllib.error.HTTPError as e:
            if e.code == 401 and not refreshed:
                refreshed = True
                _count_call(credit_limit, upath=upath, tz=tz)
                tok = access_token(
                    timeout=timeout, force=True, creds_path=creds_path, tpath=tpath
                )
                continue
            if (
                e.code == 429
                and not waited
                and e.headers.get("x-ratelimit-remaining-minute") == "0"
            ):
                try:
                    pause = float(e.headers.get("retry-after", "0"))
                except ValueError:
                    pause = 0.0
                if 0 < pause <= 30:
                    waited = True
                    time.sleep(pause + 1)
                    continue
            if e.code != 429:
                _count_call(credit_limit, upath=upath, tz=tz)
            raise SystemExit(_http_error(e))


# ---------- time helpers ----------

def site_today(tz: tzinfo) -> date:
    return datetime.now(tz).date()


def local_midnight(d: date, tz: tzinfo) -> datetime:
    return datetime.combine(d, dtime(0), tz)


def zstamp(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(s: str, tz: tzinfo) -> datetime:
    s = re.sub(r"(\.\d{6})\d+", r"\1", s.replace("Z", "+00:00"))
    return datetime.fromisoformat(s).astimezone(tz)


def naive_local(s: str, tz: tzinfo) -> str:
    return parse_ts(s, tz).strftime("%Y-%m-%d %H:%M:%S")


def _window(start_d: date, end_d: date, tz: tzinfo) -> tuple[str, str, float]:
    a = local_midnight(start_d, tz)
    b = local_midnight(end_d + timedelta(days=1), tz)
    return zstamp(a), zstamp(b), b.timestamp()


# ---------- formatting ----------

def fmt_energy(wh: float | None) -> str:
    if wh is None:
        return "—"
    kwh = wh / 1000.0
    if kwh >= 1000:
        return f"{kwh:,.1f} kWh ({kwh / 1000:.2f} MWh)"
    return f"{kwh:,.1f} kWh"


def fmt_power_w(w: float | None) -> str:
    if w is None:
        return "—"
    if abs(w) >= 1000:
        return f"{w / 1000:.2f} kW ({w:,.0f} W)"
    return f"{w:,.0f} W"


# ---------- data ----------

def _series(
    site: str,
    kind: str,
    resolution: str,
    start_d: date,
    end_d: date,
    key: str | None,
    timeout: float,
    max_age: float,
    fresh: bool = False,
    *,
    tz: tzinfo,
    **ctx: Any,
) -> dict[str, Any]:
    f, t, t_epoch = _window(start_d, end_d, tz)
    return get(
        f"/sites/{site}/{kind}",
        key,
        timeout,
        max_age=max_age,
        to_epoch=t_epoch,
        fresh=fresh,
        tz=tz,
        resolution=resolution,
        **{"from": f, "to": t},
        **ctx,
    )


def _day_power_body(
    site: str,
    d: date,
    key: str | None,
    timeout: float,
    max_age: float,
    fresh: bool = False,
    *,
    tz: tzinfo,
    **ctx: Any,
) -> tuple[list[tuple[str, float]], str | None]:
    body = _series(
        site, "power", "QUARTER_HOUR", d, d, key, timeout, max_age, fresh, tz=tz, **ctx
    )
    rows = [
        (naive_local(v["timestamp"], tz), v["value"])
        for v in body.get("values", [])
        if v.get("value") is not None
    ]
    return rows, (body.get("period") or {}).get("to")


def _sum_values(body: dict[str, Any]) -> float:
    return sum(v["value"] for v in body.get("values", []) if v.get("value") is not None)


def cmd_now(
    site: str,
    key: str | None,
    timeout: float,
    fresh: bool = False,
    *,
    tz: tzinfo | None = None,
    **ctx: Any,
) -> dict[str, Any]:
    tz = tz or resolve_tz()
    rows, period_to = _day_power_body(
        site, site_today(tz), key, timeout, MAX_AGE_NOW_S, fresh, tz=tz, **ctx
    )
    if not rows:
        return {"last_update": None, "current_power_w": None, "sample_start": None}
    start, w = rows[-1]
    end = datetime.strptime(start, "%Y-%m-%d %H:%M:%S") + timedelta(minutes=15)
    if period_to:
        end = min(
            end,
            datetime.fromisoformat(parse_ts(period_to, tz).strftime("%Y-%m-%dT%H:%M:%S")),
        )
    return {
        "last_update": end.strftime("%Y-%m-%d %H:%M:%S"),
        "current_power_w": w,
        "sample_start": start,
    }


def cmd_details(
    site: str,
    key: str | None,
    timeout: float,
    fresh: bool = False,
    *,
    tz: tzinfo | None = None,
    **ctx: Any,
) -> dict[str, Any]:
    tz = tz or resolve_tz()
    d = get(f"/sites/{site}", key, timeout, max_age=24 * 3600, fresh=fresh, tz=tz, **ctx)
    loc = d.get("location") or {}
    return {
        "id": d.get("siteId", d.get("id")),
        "name": d.get("name"),
        "status": d.get("activationStatus", d.get("status")),
        "peak_power_kw": d.get("peakPower"),
        "install_date": (d.get("installationDate") or "")[:10] or None,
        "last_update": naive_local(d["lastUpdateTime"], tz)
        if d.get("lastUpdateTime")
        else None,
        "city": ", ".join(
            x for x in (loc.get("city"), loc.get("stateCode") or loc.get("state")) if x
        ),
    }


def cmd_overview(
    site: str,
    key: str | None,
    timeout: float,
    full: bool = True,
    fresh: bool = False,
    install_date: date | None = None,
    *,
    tz: tzinfo | None = None,
    **ctx: Any,
) -> dict[str, Any]:
    tz = tz or resolve_tz()
    o = cmd_now(site, key, timeout, fresh, tz=tz, **ctx)
    o.update({"today_wh": None, "month_wh": None, "year_wh": None, "lifetime_wh": None})
    t = site_today(tz)
    o["today_wh"] = _sum_values(
        _series(site, "energy", "DAY", t, t, key, timeout, MAX_AGE_NOW_S, fresh, tz=tz, **ctx)
    )
    if full:
        o["month_wh"] = _sum_values(
            _series(
                site,
                "energy",
                "MONTH",
                t.replace(day=1),
                t,
                key,
                timeout,
                MAX_AGE_NOW_S,
                fresh,
                tz=tz,
                **ctx,
            )
        )
        o["year_wh"] = _sum_values(
            _series(
                site,
                "energy",
                "YEAR",
                t.replace(month=1, day=1),
                t,
                key,
                timeout,
                MAX_AGE_NOW_S,
                fresh,
                tz=tz,
                **ctx,
            )
        )
        inst = install_date
        if inst is None:
            det = cmd_details(site, key, timeout, fresh=False, tz=tz, **ctx)
            if det.get("install_date"):
                inst = date.fromisoformat(det["install_date"])
        if inst is not None:
            o["lifetime_wh"] = _sum_values(
                _series(
                    site,
                    "energy",
                    "TOTAL",
                    inst,
                    t,
                    key,
                    timeout,
                    MAX_AGE_NOW_S,
                    fresh,
                    tz=tz,
                    **ctx,
                )
            )
    return o


def date_chunks(start_d: date, end_d: date, time_unit: str) -> list[tuple[date, date]]:
    """Split DAY energy queries into <=31-day spans to satisfy API window limits."""
    chunk = timedelta(days=30) if time_unit == "DAY" else None
    spans: list[tuple[date, date]] = []
    cur = start_d
    while cur <= end_d:
        stop = min(end_d, cur + chunk) if chunk else end_d
        spans.append((cur, stop))
        cur = stop + timedelta(days=1)
    return spans


def cmd_energy(
    site: str,
    key: str | None,
    timeout: float,
    time_unit: str,
    start: str | None,
    end: str | None,
    fresh: bool = False,
    *,
    tz: tzinfo | None = None,
    **ctx: Any,
) -> dict[str, Any]:
    tz = tz or resolve_tz()
    today = site_today(tz)
    if not start or not end:
        if time_unit == "DAY":
            start, end = today.replace(day=1).isoformat(), today.isoformat()
        elif time_unit == "WEEK":
            start, end = (today - timedelta(days=84)).isoformat(), today.isoformat()
        elif time_unit == "MONTH":
            start, end = today.replace(month=1, day=1).isoformat(), today.isoformat()
        else:
            start, end = (today - timedelta(days=365 * 3)).isoformat(), today.isoformat()
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    rows = []
    for cur, stop in date_chunks(s, e, time_unit):
        body = _series(
            site, "energy", time_unit, cur, stop, key, timeout, MAX_AGE_NOW_S, fresh, tz=tz, **ctx
        )
        rows += [
            {"date": v["timestamp"][:10], "wh": v.get("value")}
            for v in body.get("values", [])
        ]
    total = sum(r["wh"] for r in rows if r["wh"] is not None)
    return {"time_unit": time_unit, "start": start, "end": end, "rows": rows, "total_wh": total}


def cmd_power(
    site: str,
    key: str | None,
    timeout: float,
    day: str | None,
    fresh: bool = False,
    *,
    tz: tzinfo | None = None,
    **ctx: Any,
) -> dict[str, Any]:
    tz = tz or resolve_tz()
    d = date.fromisoformat(day) if day else site_today(tz)
    samples, _ = _day_power_body(
        site, d, key, timeout, MAX_AGE_POWER_S, fresh, tz=tz, **ctx
    )
    rows = [{"time": t, "w": w} for t, w in samples]
    peak = max((r["w"] for r in rows), default=None)
    return {"date": d.isoformat(), "rows": rows, "peak_w": peak, "samples": len(rows)}


# ---------- rendering ----------

def render_overview(o: dict[str, Any]) -> str:
    lines = [
        "Solar production (SolarEdge V2):",
        f"  Now:       {fmt_power_w(o['current_power_w'])}   (newest 15-min average)",
    ]
    if o.get("today_wh") is not None:
        lines.append(f"  Today:     {fmt_energy(o['today_wh'])}")
    if o.get("month_wh") is not None:
        lines += [
            f"  Month:     {fmt_energy(o['month_wh'])}",
            f"  Year:      {fmt_energy(o['year_wh'])}",
        ]
    if o.get("lifetime_wh") is not None:
        lines.append(f"  Lifetime:  {fmt_energy(o['lifetime_wh'])}")
    lines.append(f"  As of:     {o['last_update']}")
    return "\n".join(lines)


def render_details(d: dict[str, Any]) -> str:
    return (
        "System:\n"
        f"  Site:      {d['name']} (id {d['id']})\n"
        f"  Status:    {d['status']}\n"
        f"  Peak DC:   {d['peak_power_kw']} kW\n"
        f"  Installed: {d['install_date']}    Last update: {d['last_update']}\n"
        f"  Location:  {d['city']}"
    )


def render_energy(e: dict[str, Any]) -> str:
    lines = [f"Production energy ({e['time_unit']}, {e['start']} → {e['end']}):"]
    for r in e["rows"]:
        if r["wh"] is None:
            continue
        lines.append(f"  {r['date'][:10]}   {fmt_energy(r['wh'])}")
    lines.append(f"  {'TOTAL':<10}   {fmt_energy(e['total_wh'])}")
    return "\n".join(lines)


def render_power(p: dict[str, Any]) -> str:
    lines = [
        f"Production power ({p['date']}, 15-min samples, n={p['samples']}):",
        f"  Peak: {fmt_power_w(p['peak_w'])}",
    ]
    for r in p["rows"]:
        if r["w"]:
            lines.append(f"  {r['time'][11:16]}   {fmt_power_w(r['w'])}")
    return "\n".join(lines)


def cmd_status(
    tpath: Path | None = None,
    upath: Path | None = None,
    tz: tzinfo | None = None,
    credit_limit: int = DEFAULT_CREDIT_LIMIT,
) -> str:
    tz = tz or resolve_tz()
    path = tpath or token_path()
    t = cred_store.read_json(path)
    month, calls = read_usage(upath=upath, tz=tz)
    lines = ["SolarEdge V2 status (0 credits):"]
    if not t:
        lines.append(f"  Grant:    NONE at {path} — run: solaredge.py login")
    else:
        left = t.get("obtained_at", 0) + t.get("expires_in", 0) - time.time()
        access_msg = (
            f"valid, {int(left // 60)} min left"
            if left > 0
            else "expired (refreshes on next use)"
        )
        lines.append(f"  Access:   {access_msg}")
        lines.append(
            f"  Refresh:  last rotated {(time.time() - t.get('obtained_at', 0)) / 86400:.1f} "
            "days ago (~30-day rolling lifetime)"
        )
    lines.append(f"  Credits:  {calls}/{credit_limit} calls counted since {month}-01")
    return "\n".join(lines)


# ---------- OAuth2 browser grant ----------

def _exchange_code(
    code: str,
    timeout: float,
    creds_path: str | Path | None = None,
    cli_site: str | None = None,
    tpath: Path | None = None,
) -> None:
    app = app_creds(creds_path)
    if not (app.get("client_id") and app.get("client_secret")):
        sys.exit(
            "Missing SolarEdge V2 client_id / client_secret — set env vars or "
            f"store them in {cred_store.default_creds_path('solaredge')}."
        )
    redirect_uri = app.get("redirect_uri") or DEFAULT_REDIRECT_URI
    try:
        d = _token_request(
            {
                "grant_type": "authorization_code",
                "code": code,
                "client_id": app["client_id"],
                "client_secret": app["client_secret"],
                "redirect_uri": redirect_uri,
            },
            timeout,
        )
    except urllib.error.HTTPError as e:
        sys.exit(
            f"SolarEdge refused the authorization code (HTTP {e.code}: "
            f"{e.read().decode('utf-8', 'replace')[:200]})."
        )
    path = tpath or token_path()
    with cred_store.file_lock(path.parent / f"{path.name}.lock", mode=0o600):
        cred_store.write_json_atomic(
            path,
            _build_token_record(d, cli_site or app.get("site_id")),
            mode=0o600,
        )
    print(f"Grant saved to {path} (mode 0600). Run `solaredge.py status` to confirm.")


def cmd_login(
    url: str | None,
    code: str | None,
    timeout: float,
    creds_path: str | Path | None = None,
    cli_site: str | None = None,
    tpath: Path | None = None,
) -> None:
    if url:
        code = (
            urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("code") or [None]
        )[0]
        if not code:
            sys.exit("No ?code= parameter found in that URL.")
    if code:
        _exchange_code(code, timeout, creds_path=creds_path, cli_site=cli_site, tpath=tpath)
        return
    app = app_creds(creds_path)
    if not app.get("client_id"):
        sys.exit(
            "Missing SolarEdge V2 client_id — set SOLAREDGE_CLIENT_ID or store it in "
            f"{cred_store.default_creds_path('solaredge')}."
        )
    redirect_uri = app.get("redirect_uri") or DEFAULT_REDIRECT_URI
    parsed = urllib.parse.urlparse(redirect_uri)
    port = parsed.port or 8765
    auth = AUTHORIZE_URL + "?" + urllib.parse.urlencode(
        {
            "client_id": app["client_id"],
            "scope": SCOPES,
            "redirect_uri": redirect_uri,
            "state": secrets.token_urlsafe(8),
            "access_duration": 24,
        }
    )
    print("Open this URL, sign in to SolarEdge, and approve access:\n\n  " + auth + "\n")
    print(
        f"Waiting up to 5 minutes for callback on 127.0.0.1:{port} ... "
        "(or Ctrl-C and re-run with --url '<callback URL>')",
        flush=True,
    )
    got: dict[str, str] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if self.path.startswith(parsed.path or "/callback") and q.get("code"):
                got["code"] = q["code"][0]
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"SolarEdge access granted. You can close this tab.")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", port), Handler)
    srv.timeout = 300
    deadline = time.time() + 300
    while "code" not in got and time.time() < deadline:
        srv.handle_request()
    if "code" not in got:
        sys.exit("No OAuth callback received.")
    _exchange_code(
        got["code"], timeout, creds_path=creds_path, cli_site=cli_site, tpath=tpath
    )


# ---------- main ----------

def main() -> None:
    p = argparse.ArgumentParser(
        description="SolarEdge Monitoring API V2 CLI (OAuth2, cache, credit guard)."
    )
    p.add_argument(
        "command",
        nargs="?",
        default="overview",
        choices=[
            "now",
            "overview",
            "details",
            "energy",
            "power",
            "all",
            "raw",
            "status",
            "login",
        ],
    )
    p.add_argument("arg", nargs="?", help="energy: DAY/WEEK/MONTH/YEAR; raw: endpoint path")
    p.add_argument("--site", "--site-id", dest="site", help="SolarEdge site ID")
    p.add_argument("--creds", help="path to 0600 credentials JSON file")
    p.add_argument("--start", help="energy start date YYYY-MM-DD")
    p.add_argument("--end", help="energy end date YYYY-MM-DD")
    p.add_argument("--date", help="power/energy: single local day YYYY-MM-DD")
    p.add_argument("--url", help="login: callback URL from browser address bar")
    p.add_argument("--code", help="login: authorization code")
    p.add_argument("--timeout", type=float, default=20.0)
    p.add_argument("--fresh", action="store_true", help="bypass disk cache")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    creds = app_creds(args.creds)
    tz = resolve_tz(creds)
    limit = resolve_credit_limit(creds)

    if args.command == "status":
        print(cmd_status(tz=tz, credit_limit=limit))
        return
    if args.command == "login":
        cmd_login(args.url, args.code, args.timeout, creds_path=args.creds, cli_site=args.site)
        return

    try:
        site = resolve_site_id(args.site, creds=creds)
        inst_str = creds.get("install_date")
        inst_date = date.fromisoformat(inst_str) if inst_str else None
        ctx = {"creds_path": args.creds, "tz": tz, "credit_limit": limit}

        if args.command == "raw":
            if not args.arg:
                p.error("raw requires an endpoint path, e.g. raw overview")
            path, _, q = args.arg.partition("?")
            full = path if path.startswith("/") else f"/sites/{site}/{path}"
            print(
                json.dumps(
                    get(
                        full,
                        None,
                        args.timeout,
                        fresh=True,
                        **dict(urllib.parse.parse_qsl(q)),
                        **ctx,
                    ),
                    indent=2,
                )
            )
            return

        data: dict[str, Any] = {}
        if args.command == "now":
            data["overview"] = cmd_now(site, None, args.timeout, args.fresh, **ctx)
        elif args.command in ("overview", "all"):
            data["overview"] = cmd_overview(
                site, None, args.timeout, fresh=args.fresh, install_date=inst_date, **ctx
            )
            if args.command == "all":
                data["details"] = cmd_details(site, None, args.timeout, args.fresh, **ctx)
        elif args.command == "details":
            data["details"] = cmd_details(site, None, args.timeout, args.fresh, **ctx)
        elif args.command == "energy":
            tu = (args.arg or "DAY").upper()
            if tu not in ("DAY", "WEEK", "MONTH", "YEAR"):
                p.error("energy timeUnit must be DAY/WEEK/MONTH/YEAR")
            if args.date:
                if args.start or args.end:
                    p.error("energy: give --date or --start/--end, not both")
                args.start = args.end = args.date
            data["energy"] = cmd_energy(
                site, None, args.timeout, tu, args.start, args.end, args.fresh, **ctx
            )
        elif args.command == "power":
            data["power"] = cmd_power(
                site, None, args.timeout, args.date, args.fresh, **ctx
            )

        if args.json:
            print(json.dumps(data, indent=2))
            return

        blocks = []
        if "overview" in data:
            blocks.append(render_overview(data["overview"]))
        if "details" in data:
            blocks.append(render_details(data["details"]))
        if "energy" in data:
            blocks.append(render_energy(data["energy"]))
        if "power" in data:
            blocks.append(render_power(data["power"]))
        print("\n\n".join(blocks))

    except (NoGrant, CreditBudgetExceeded) as e:
        sys.exit(str(e))
    except urllib.error.URLError as e:
        sys.exit(f"ERROR reaching SolarEdge: {e}")


if __name__ == "__main__":
    main()
