#!/usr/bin/env python3
"""ted5000.py — local XML + gzip history CLI for TED Pro / TED 5000 gateways.

The Energy Detective (TED Pro / TED 5000) manufacturer cloud service is defunct,
but the gateway exposes a read-only local HTTP XML API and gzip-compressed
history export endpoint on the LAN — no cloud, no account, no third-party deps.

Channel names (MTUs and Spyder circuit groups) are discovered dynamically from
the gateway's own `SystemSettings.xml` (with optional overrides via config file
or --channels JSON).

Configuration (env vars override ~/.config/local-home-clis/ted5000.json):
  TED5000_HOST      Gateway IP address or LAN hostname (or pass --host)
  TED5000_CONFIG    Optional path to JSON config file

Endpoints (all under http://<host>/api/ unless noted):
  SystemOverview.xml  per-MTU live power / voltage / PF / apparent power
  DashData.xml        dashboard totals (now / today / MTD / avg / projected)
  SpyderData.xml      per-circuit (Spyder group) now / today / MTD
  Rate.xml            electricity rate + billing-cycle days remaining
  SystemSettings.xml  gateway ID, MTU names, Spyder circuit group names
  /history/export.xml gzip-compressed historical kWh series (already in kWh)

Unit decoding on /api/ endpoints:
  Value / Now / KVA   watts / VA
  Voltage             ÷ 10     -> volts (V)
  PF                  ÷ 1000   -> power factor (0–1)
  TDY/MTD/Avg/Proj    Wh ÷ 1000 -> kWh
  Rate.Value          ÷ 100000 -> currency/kWh

Pure Python 3.10+ stdlib.

Usage:
  ted5000.py live        per-MTU instantaneous power, voltage, PF
  ted5000.py dash        dashboard totals (now/today/MTD/avg/projected)
  ted5000.py circuits    per-circuit (Spyder) now/today/MTD
  ted5000.py rate        electricity rate + billing cycle
  ted5000.py settings    gateway / MTU / circuit configuration
  ted5000.py history     historical energy series (--kind, --channel, --count)
  ted5000.py day         all discovered channels for one YYYY-MM-DD (--date)
  ted5000.py all         live + dash + circuits + rate (default)
  ted5000.py raw <Name.xml>   dump raw XML of any /api/ endpoint
  Flags: --host <ip-or-name> · --config <path> · --timeout <s> · --json
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cred_store

# history/export.xml selectors: kind -> (T, D)
HISTORY_KINDS: dict[str, tuple[int, int]] = {
    "mtu-hourly": (3, 0),
    "mtu-daily": (4, 0),
    "spyder-daily": (3, 1),
    "spyder-monthly": (4, 1),
}

ENV_MAP = {
    "host": "TED5000_HOST",
}


def resolve_host(cli_host: str | None = None, config_path: str | Path | None = None) -> str:
    if cli_host:
        return cli_host.strip()
    creds = cred_store.load_creds(
        "ted5000", ENV_MAP, creds_path=config_path, env_file_var="TED5000_CONFIG"
    )
    host = creds.get("host")
    if not host:
        sys.exit(
            "missing gateway host — pass --host <ip-or-hostname>, set TED5000_HOST, "
            f"or store {{\"host\": \"...\"}} in {cred_store.default_creds_path('ted5000')}."
        )
    return host


def load_channel_overrides(
    config_path: str | Path | None = None,
) -> tuple[dict[int, str], dict[int, str]]:
    """Optional channel label overrides from config JSON (`mtu_channels`, `spyder_channels`)."""
    cfg = cred_store.load_config_file(
        "ted5000", creds_path=config_path, env_file_var="TED5000_CONFIG"
    )
    mtu_ov: dict[int, str] = {}
    spy_ov: dict[int, str] = {}
    for raw_k, v in (cfg.get("mtu_channels") or {}).items():
        if str(v).strip():
            mtu_ov[int(raw_k)] = str(v).strip()
    for raw_k, v in (cfg.get("spyder_channels") or {}).items():
        if str(v).strip():
            spy_ov[int(raw_k)] = str(v).strip()
    return mtu_ov, spy_ov


def fetch(host: str, endpoint: str, timeout: float) -> str:
    url = f"http://{host}/api/{endpoint}"
    req = urllib.request.Request(url, headers={"Accept": "text/xml"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_xml(host: str, endpoint: str, timeout: float) -> ET.Element:
    return ET.fromstring(fetch(host, endpoint, timeout))


def decode_history_payload(raw: bytes) -> str:
    """Decompress history/export.xml when gzip magic bytes (0x1f 0x8b) are present."""
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return raw.decode("utf-8", errors="replace")


def fetch_history(
    host: str, t: int, d: int, m: int, count: int, timeout: float
) -> str:
    """GET /history/export.xml, transparently handling mandatory gzip responses."""
    url = f"http://{host}/history/export.xml?T={t}&D={d}&M={m}&C={count}"
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return decode_history_payload(raw)


def parse_history_xml(xml_text: str) -> list[dict[str, Any]]:
    """Parse history/export.xml rows.

    POWER on /history/export.xml is already in kWh (unlike /api/ TDY/MTD, which
    are raw Wh). TIME is a Unix epoch naming the start of the period in local
    time; duplicate timestamps are deduplicated keeping the first occurrence.
    """
    root = ET.fromstring(xml_text)
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in root:
        tnode = row.find("TIME")
        pnode = row.find("POWER")
        if tnode is None or pnode is None or not (tnode.text or "").strip():
            continue
        ts = int(tnode.text.strip())
        if ts in seen:
            continue
        seen.add(ts)
        try:
            kwh = float((pnode.text or "").strip())
        except ValueError:
            kwh = None
        cnode = row.find("COST")
        try:
            cost = float((cnode.text or "").strip()) if cnode is not None else None
        except ValueError:
            cost = None
        stamp = datetime.fromtimestamp(ts)
        out.append(
            {
                "period_start": stamp.strftime("%Y-%m-%d %H:%M"),
                "date": stamp.strftime("%Y-%m-%d"),
                "kwh": kwh,
                "cost": cost,
            }
        )
    return out


def parse_history(
    host: str, kind: str, channel: int, count: int, timeout: float
) -> list[dict[str, Any]]:
    t, d = HISTORY_KINDS[kind]
    xml_text = fetch_history(host, t, d, channel, count, timeout)
    return parse_history_xml(xml_text)


# ---------- strict numeric XML helpers ----------

def _int_strict(el: ET.Element, path: str | None) -> int | None:
    """Parse a measurement integer, returning None when absent/empty/invalid.

    Preserves the distinction between a real zero measurement (0 W) and a
    missing or unplugged sensor (None -> JSON null / rendered '-').
    """
    node = el.find(path) if path else el
    if node is None or node.text is None or not node.text.strip():
        return None
    try:
        return int(node.text.strip())
    except ValueError:
        return None


def _scaled(el: ET.Element, path: str | None, divisor: float) -> float | None:
    v = _int_strict(el, path)
    return None if v is None else v / divisor


def _int(el: ET.Element, path: str | None, default: int = 0) -> int:
    """Parse a structural integer (counts, IDs, indices) with a numeric fallback."""
    val = _int_strict(el, path)
    return default if val is None else val


# ---------- pure XML parsers ----------

def parse_settings_xml(root: ET.Element) -> dict[str, Any]:
    mtus: dict[int, str] = {}
    for mtu in root.findall(".//MTUs/MTU"):
        num = _int(mtu, "MTUNumber")
        desc = (mtu.findtext("MTUDescription") or "").strip()
        if num:
            mtus[num] = desc or f"MTU{num}"
    mtu_count = _int(root, "NumberMTU") or len(mtus)
    mtu_types = {i: _int(root, f".//MTUType{i}") for i in range(1, 5)}
    spyder_groups: list[list[str]] = []
    for spy in root.findall(".//Spyders/Spyder"):
        groups = [(g.findtext("Description") or "").strip() for g in spy.findall("Group")]
        spyder_groups.append(groups)
    gw = root.find(".//Gateway")
    gateway: dict[str, str] = {}
    if gw is not None:
        gateway = {
            "id": (gw.findtext("GatewayID") or "").strip(),
            "description": (gw.findtext("GatewayDescription") or "").strip(),
        }
    return {
        "mtus": mtus,
        "mtu_count": mtu_count,
        "mtu_types": mtu_types,
        "spyder_groups": spyder_groups,
        "gateway": gateway,
    }


def discover_channels(
    settings: dict[str, Any],
    mtu_overrides: dict[int, str] | None = None,
    spyder_overrides: dict[int, str] | None = None,
) -> tuple[dict[int, str], dict[int, str]]:
    """Build MTU and Spyder channel maps dynamically from SystemSettings.xml."""
    mtu_channels: dict[int, str] = {}
    count = settings.get("mtu_count", 0)
    for n in range(1, max(count, max(settings.get("mtus", {}).keys(), default=0)) + 1):
        if count and n > count:
            break
        mtu_channels[n] = settings.get("mtus", {}).get(n) or f"MTU{n}"
    if mtu_overrides:
        mtu_channels.update(mtu_overrides)

    spyder_channels: dict[int, str] = {}
    ch = 1
    for groups in settings.get("spyder_groups", []):
        for desc in groups:
            if desc:
                spyder_channels[ch] = desc
            ch += 1
    if spyder_overrides:
        spyder_channels.update(spyder_overrides)

    return mtu_channels, spyder_channels


def parse_live_xml(root: ET.Element, names: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for i in range(1, 5):
        mtu = root.find(f".//MTU{i}")
        if mtu is None:
            continue
        if names.get("mtu_count") and i > names["mtu_count"]:
            continue
        out.append(
            {
                "mtu": i,
                "name": names.get("mtus", {}).get(i, f"MTU{i}"),
                "power_w": _int_strict(mtu, "Value"),
                "kva": _int_strict(mtu, "KVA"),
                "pf": _scaled(mtu, "PF", 1000.0),
                "voltage_v": _scaled(mtu, "Voltage", 10.0),
            }
        )
    return out


def parse_dash_xml(root: ET.Element) -> dict[str, Any]:
    return {
        "now_w": _int_strict(root, "Now"),
        "today_kwh": _scaled(root, "TDY", 1000.0),
        "mtd_kwh": _scaled(root, "MTD", 1000.0),
        "daily_avg_kwh": _scaled(root, "Avg", 1000.0),
        "projected_month_kwh": _scaled(root, "Proj", 1000.0),
        "voltage_v": _scaled(root, "Voltage", 10.0),
    }


def parse_circuits_xml(root: ET.Element, names: dict[str, Any]) -> list[dict[str, Any]]:
    groups_cfg = names.get("spyder_groups", [])
    circuits = []
    for s_idx, spy in enumerate(root.findall("Spyder")):
        cfg = groups_cfg[s_idx] if s_idx < len(groups_cfg) else []
        for g_idx, grp in enumerate(spy.findall("Group")):
            name = cfg[g_idx] if g_idx < len(cfg) else ""
            now = _int(grp, "Now")
            tdy = _int(grp, "TDY")
            mtd = _int(grp, "MTD")
            if not name and now == 0 and tdy == 0 and mtd == 0:
                continue
            circuits.append(
                {
                    "spyder": s_idx + 1,
                    "group": g_idx + 1,
                    "name": name or f"S{s_idx + 1}G{g_idx + 1}",
                    "now_w": now,
                    "today_kwh": tdy / 1000.0,
                    "mtd_kwh": mtd / 1000.0,
                }
            )
    return circuits


def parse_rate_xml(root: ET.Element) -> dict[str, Any]:
    ts = _int(root, "Time")
    return {
        "device_time": datetime.fromtimestamp(ts).isoformat() if ts else None,
        "rate_per_kwh": _int(root, "Value") / 100000.0,
        "tier": _int(root, "Tier"),
        "tou": _int(root, "TOU"),
        "meter_read_day": _int(root, "MeterReadDate"),
        "days_left_in_cycle": _int(root, "DaysLeft"),
    }


# ---------- HTTP-backed wrappers ----------

def parse_settings(host: str, timeout: float) -> dict[str, Any]:
    return parse_settings_xml(fetch_xml(host, "SystemSettings.xml", timeout))


def parse_live(host: str, timeout: float, names: dict[str, Any]) -> list[dict[str, Any]]:
    return parse_live_xml(fetch_xml(host, "SystemOverview.xml", timeout), names)


def parse_dash(host: str, timeout: float) -> dict[str, Any]:
    return parse_dash_xml(fetch_xml(host, "DashData.xml", timeout))


def parse_circuits(host: str, timeout: float, names: dict[str, Any]) -> list[dict[str, Any]]:
    return parse_circuits_xml(fetch_xml(host, "SpyderData.xml", timeout), names)


def parse_rate(host: str, timeout: float) -> dict[str, Any]:
    return parse_rate_xml(fetch_xml(host, "Rate.xml", timeout))


def day_totals(
    host: str,
    date_str: str,
    timeout: float,
    count: int = 35,
    mtu_channels: dict[int, str] | None = None,
    spyder_channels: dict[int, str] | None = None,
) -> tuple[dict[str, float | None], list[str]]:
    """Return (totals_by_channel_name, missing_channel_names) for one YYYY-MM-DD."""
    if mtu_channels is None or spyder_channels is None:
        settings = parse_settings(host, timeout)
        disc_mtu, disc_spy = discover_channels(settings)
        mtu_channels = disc_mtu if mtu_channels is None else mtu_channels
        spyder_channels = disc_spy if spyder_channels is None else spyder_channels

    totals: dict[str, float | None] = {}
    missing: list[str] = []
    for ch, name in sorted(mtu_channels.items()):
        rows = {
            r["date"]: r["kwh"]
            for r in parse_history(host, "mtu-daily", ch, count, timeout)
        }
        if date_str in rows:
            totals[name] = rows[date_str]
        else:
            missing.append(name)
    for ch, name in sorted(spyder_channels.items()):
        rows = {
            r["date"]: r["kwh"]
            for r in parse_history(host, "spyder-daily", ch, count, timeout)
        }
        if date_str in rows:
            totals[name] = rows[date_str]
        else:
            missing.append(name)
    return totals, missing


# ---------- rendering ----------

def _fmt_opt(val: Any, fmt: str, unit: str = "") -> str:
    if val is None:
        return "-"
    return f"{format(val, fmt)}{unit}"


def render_live(live: list[dict[str, Any]]) -> str:
    lines = ["Live power (per MTU):"]
    for m in live:
        pw = _fmt_opt(m["power_w"], ">7,", " W")
        v = _fmt_opt(m["voltage_v"], ".1f", " V")
        pf = _fmt_opt(m["pf"], ".2f")
        kva = _fmt_opt(m["kva"], ",", " VA")
        lines.append(f"  MTU{m['mtu']} {m['name']:<12} {pw:>9}   {v:>7}   PF {pf:<4}   {kva}")
    return "\n".join(lines)


def render_dash(d: dict[str, Any]) -> str:
    return (
        "Dashboard totals:\n"
        f"  Now:           {_fmt_opt(d['now_w'], '>8,', ' W')}\n"
        f"  Today:         {_fmt_opt(d['today_kwh'], '>8.1f', ' kWh')}\n"
        f"  Month-to-date: {_fmt_opt(d['mtd_kwh'], '>8.1f', ' kWh')}\n"
        f"  Daily avg:     {_fmt_opt(d['daily_avg_kwh'], '>8.1f', ' kWh')}\n"
        f"  Projected mo.: {_fmt_opt(d['projected_month_kwh'], '>8.1f', ' kWh')}\n"
        f"  Voltage:       {_fmt_opt(d['voltage_v'], '>8.1f', ' V')}"
    )


def render_circuits(circuits: list[dict[str, Any]]) -> str:
    lines = [
        "Circuits (Spyder groups):",
        f"  {'circuit':<14} {'now':>8} {'today':>10} {'month':>10}",
    ]
    for c in circuits:
        lines.append(
            f"  {c['name']:<14} {c['now_w']:>6,} W "
            f"{c['today_kwh']:>8.2f} kWh {c['mtd_kwh']:>8.2f} kWh"
        )
    return "\n".join(lines)


def render_rate(r: dict[str, Any]) -> str:
    return (
        "Rate / billing:\n"
        f"  Rate:            ${r['rate_per_kwh']:.5f} /kWh\n"
        f"  Days left/cycle: {r['days_left_in_cycle']}\n"
        f"  Meter read day:  {r['meter_read_day']}\n"
        f"  Device clock:    {r['device_time']}"
    )


def render_settings(s: dict[str, Any]) -> str:
    lines = [
        f"Gateway: {s['gateway'].get('description', '?')} "
        f"(ID {s['gateway'].get('id', '?')})",
        f"MTUs ({s['mtu_count']} active):",
    ]
    for n, name in sorted(s["mtus"].items()):
        if not s["mtu_count"] or n <= s["mtu_count"]:
            lines.append(f"  MTU{n}: {name}  (type {s['mtu_types'].get(n)})")
    for i, groups in enumerate(s["spyder_groups"], 1):
        named = [g for g in groups if g]
        if named:
            lines.append(f"Spyder {i} circuits: {', '.join(named)}")
    return "\n".join(lines)


def render_day(date_str: str, totals: dict[str, float | None], missing: list[str]) -> str:
    lines = [f"Daily energy — {date_str}"]
    for name, val in totals.items():
        if val is not None:
            lines.append(f"  {name:<14} {val:>8.3f} kWh")
        else:
            lines.append(f"  {name:<14}        -")
    if missing:
        lines.append(f"  (no data returned for: {', '.join(missing)})")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Read a TED Pro / TED 5000 energy monitor over its local XML API."
    )
    p.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=[
            "live",
            "dash",
            "circuits",
            "rate",
            "settings",
            "all",
            "raw",
            "history",
            "day",
        ],
    )
    p.add_argument(
        "endpoint", nargs="?", help="for 'raw': /api/ file, e.g. SystemOverview.xml"
    )
    p.add_argument("--host", help="gateway IP address or LAN hostname")
    p.add_argument("--config", help="path to JSON config file")
    p.add_argument("--timeout", type=float, default=8.0)
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--kind",
        default="mtu-daily",
        choices=sorted(HISTORY_KINDS),
        help="history: series selector (default mtu-daily)",
    )
    p.add_argument("--channel", type=int, default=1, help="history: channel number")
    p.add_argument("--count", type=int, default=10, help="history/day: period count")
    p.add_argument("--date", help="day: YYYY-MM-DD (default: yesterday)")
    args = p.parse_args()

    host = resolve_host(args.host, args.config)
    mtu_ov, spy_ov = load_channel_overrides(args.config)

    try:
        if args.command == "raw":
            if not args.endpoint:
                p.error("raw requires an endpoint, e.g. raw SystemOverview.xml")
            sys.stdout.write(fetch(host, args.endpoint, args.timeout))
            return

        if args.command == "history":
            settings = parse_settings(host, args.timeout)
            mtu_ch, spy_ch = discover_channels(settings, mtu_ov, spy_ov)
            rows = parse_history(host, args.kind, args.channel, args.count, args.timeout)
            if args.json:
                print(
                    json.dumps(
                        {"kind": args.kind, "channel": args.channel, "rows": rows},
                        indent=2,
                    )
                )
            else:
                table = spy_ch if args.kind.startswith("spyder") else mtu_ch
                label = table.get(args.channel, f"ch{args.channel}")
                print(f"{args.kind} — channel {args.channel} ({label})")
                for r in rows:
                    kwh = "-" if r["kwh"] is None else f"{r['kwh']:.3f}"
                    print(f"  {r['period_start']}  {kwh:>10} kWh")
            return

        if args.command == "day":
            date_str = args.date or (datetime.now() - timedelta(days=1)).strftime(
                "%Y-%m-%d"
            )
            settings = parse_settings(host, args.timeout)
            mtu_ch, spy_ch = discover_channels(settings, mtu_ov, spy_ov)
            totals, missing = day_totals(
                host,
                date_str,
                args.timeout,
                max(args.count, 35),
                mtu_channels=mtu_ch,
                spyder_channels=spy_ch,
            )
            if args.json:
                print(
                    json.dumps(
                        {"date": date_str, "kwh": totals, "missing": missing}, indent=2
                    )
                )
            else:
                print(render_day(date_str, totals, missing))
            return

        names = parse_settings(host, args.timeout)
        data: dict[str, Any] = {}
        if args.command in ("live", "all"):
            data["live"] = parse_live(host, args.timeout, names)
        if args.command in ("dash", "all"):
            data["dash"] = parse_dash(host, args.timeout)
        if args.command in ("circuits", "all"):
            data["circuits"] = parse_circuits(host, args.timeout, names)
        if args.command in ("rate", "all"):
            data["rate"] = parse_rate(host, args.timeout)
        if args.command == "settings":
            data["settings"] = names

        if args.json:
            print(json.dumps(data, indent=2))
            return

        blocks = []
        if "settings" in data:
            blocks.append(render_settings(data["settings"]))
        if "live" in data:
            blocks.append(render_live(data["live"]))
        if "dash" in data:
            blocks.append(render_dash(data["dash"]))
        if "circuits" in data:
            blocks.append(render_circuits(data["circuits"]))
        if "rate" in data:
            blocks.append(render_rate(data["rate"]))
        print("\n\n".join(blocks))

    except urllib.error.URLError as e:
        sys.exit(
            f"ERROR reaching TED gateway at {host}: {e}. "
            "Check LAN reachability and host IP."
        )
    except ET.ParseError as e:
        sys.exit(f"ERROR parsing TED XML: {e}")


if __name__ == "__main__":
    main()
