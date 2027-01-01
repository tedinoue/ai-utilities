#!/usr/bin/env python3
"""kasa.py — local TCP:9999 autokey-XOR CLI for TP-Link Kasa smart plugs
and their onboard firmware schedules.

Speaks the local TP-Link Smart Home Protocol on TCP port 9999 (4-byte
big-endian length prefix + autokey-XOR obfuscated JSON, initial key 0xAB = 171).
No cloud, no account, zero third-party dependencies.

Device hostnames/IPs are passed directly on the CLI or mapped via aliases in
KASA_HOSTS (JSON object or `alias=host,alias2=host2`) or
~/.config/local-home-clis/kasa.json:
  {"hosts": {"patio": "plug1.lan", "lamp": "192.0.2.50"}, "default": "patio"}

Environment variables:
  KASA_HOSTS         Alias map (JSON dict or comma-separated alias=host pairs)
  KASA_DEFAULT_HOST  Optional default alias or hostname when omitted on CLI
  KASA_CONFIG        Optional path to JSON config file

Pure Python 3.10+ stdlib.

Usage:
  kasa.py status <host-or-alias>
  kasa.py on     <host-or-alias>
  kasa.py off    <host-or-alias>

  kasa.py schedule [list] <host-or-alias>
  kasa.py schedule add HH:MM on|off [days] <host-or-alias>
  kasa.py schedule del <rule-id> <host-or-alias>
  kasa.py schedule clear <host-or-alias>
  Flags: --config <path> · --timeout <s> · --json
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
from pathlib import Path
from typing import Any

import cred_store

TIMEOUT = 8.0
PORT = 9999
INIT_KEY = 171  # 0xAB

_DAY_ABBR = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"]


# ---------- protocol framing & autokey-XOR ----------

def encrypt(text: str) -> bytes:
    """Autokey-XOR obfuscation used by TP-Link Kasa TCP:9999 devices."""
    key = INIT_KEY
    out = bytearray()
    for byte in text.encode("utf-8"):
        key ^= byte
        out.append(key)
    return bytes(out)


def decrypt(data: bytes) -> str:
    """Inverse of `encrypt`."""
    key = INIT_KEY
    out = bytearray()
    for byte in data:
        out.append(key ^ byte)
        key = byte
    return out.decode("utf-8", errors="replace")


def encode_packet(obj: dict[str, Any]) -> bytes:
    msg = json.dumps(obj, separators=(",", ":"))
    payload = encrypt(msg)
    return struct.pack(">I", len(payload)) + payload


def decode_packet(packet: bytes) -> dict[str, Any]:
    if len(packet) < 4:
        raise ValueError("packet shorter than 4-byte length header")
    length = struct.unpack(">I", packet[:4])[0]
    body = packet[4 : 4 + length]
    if len(body) < length:
        raise ValueError(f"truncated packet: expected {length} bytes, got {len(body)}")
    return json.loads(decrypt(body))


def _recvn(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(4096, n - len(buf)))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def send(host: str, obj: dict[str, Any], timeout: float = TIMEOUT, port: int = PORT) -> dict[str, Any]:
    pkt = encode_packet(obj)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect((host, port))
        sock.sendall(pkt)
        hdr = _recvn(sock, 4)
        if len(hdr) < 4:
            sys.exit(f"short/no response from {host}:{port}")
        length = struct.unpack(">I", hdr)[0]
        body = _recvn(sock, length)
    finally:
        sock.close()
    return json.loads(decrypt(body[:length]))


# ---------- host alias resolution ----------

def load_host_config(config_path: str | Path | None = None) -> tuple[dict[str, str], str | None]:
    """Load alias->host map and optional default from config file and env vars."""
    cfg = cred_store.load_config_file(
        "kasa", creds_path=config_path, env_file_var="KASA_CONFIG"
    )
    hosts: dict[str, str] = {}
    if isinstance(cfg.get("hosts"), dict):
        for k, v in cfg["hosts"].items():
            if str(k).strip() and str(v).strip():
                hosts[" ".join(str(k).strip().lower().split())] = str(v).strip()

    default_host = cfg.get("default")
    if isinstance(default_host, str) and default_host.strip():
        default_host = default_host.strip()
    else:
        default_host = None

    env_hosts = os.environ.get("KASA_HOSTS", "").strip()
    if env_hosts:
        if env_hosts.startswith("{"):
            try:
                parsed = json.loads(env_hosts)
                if isinstance(parsed, dict):
                    for k, v in parsed.items():
                        if str(k).strip() and str(v).strip():
                            hosts[" ".join(str(k).strip().lower().split())] = str(v).strip()
            except ValueError as e:
                sys.exit(f"invalid JSON in KASA_HOSTS: {e}")
        else:
            for pair in env_hosts.split(","):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    if k.strip() and v.strip():
                        hosts[" ".join(k.strip().lower().split())] = v.strip()

    env_default = os.environ.get("KASA_DEFAULT_HOST", "").strip()
    if env_default:
        default_host = env_default

    return hosts, default_host


def host_for(
    name: str | None,
    hosts: dict[str, str] | None = None,
    default_host: str | None = None,
) -> str:
    alias_map = hosts or {}
    target = name or default_host
    if not target:
        sys.exit(
            "missing Kasa host/alias — pass a hostname/IP on the CLI, or configure "
            "KASA_HOSTS / KASA_DEFAULT_HOST."
        )
    key = " ".join(target.strip().lower().split())
    if key in alias_map:
        return alias_map[key]
    if "." in target or ":" in target or target.lower() == "localhost":
        return target
    hits = [h for k, h in alias_map.items() if key in k]
    if len(hits) == 1:
        return hits[0]
    known = ", ".join(sorted(alias_map)) or "(none configured)"
    sys.exit(f"unknown Kasa alias '{target}'. Known aliases: {known} (or pass a host/IP).")


# ---------- device operations ----------

def get_sysinfo(host: str, timeout: float = TIMEOUT) -> dict[str, Any]:
    return send(host, {"system": {"get_sysinfo": {}}}, timeout=timeout)["system"][
        "get_sysinfo"
    ]


def cmd_status(host: str, timeout: float = TIMEOUT, as_json: bool = False) -> None:
    info = get_sysinfo(host, timeout=timeout)
    if as_json:
        print(json.dumps(info, indent=2))
        return
    state = "ON" if info.get("relay_state") else "OFF"
    print(f"{info.get('alias')} [{info.get('model')}]  {state}")


def cmd_set(host: str, on: bool, timeout: float = TIMEOUT) -> None:
    r = send(
        host,
        {"system": {"set_relay_state": {"state": 1 if on else 0}}},
        timeout=timeout,
    )
    err = r.get("system", {}).get("set_relay_state", {}).get("err_code", 0)
    if err:
        sys.exit(f"Kasa set failed at {host} (err {err})")
    print(f"OK: {host} -> {'ON' if on else 'OFF'}")


# ---------- onboard firmware schedules ----------

def parse_days(spec: str) -> list[int]:
    """Weekday spec -> 7-flag wday list (index 0 = Sun .. 6 = Sat)."""
    if not spec:
        return [1] * 7
    s = " ".join(spec.strip().lower().split())
    if s in ("daily", "all", "everyday", "every day"):
        return [1] * 7
    if s == "weekdays":
        return [0, 1, 1, 1, 1, 1, 0]
    if s == "weekends":
        return [1, 0, 0, 0, 0, 0, 1]
    wday = [0] * 7
    for tok in s.split(","):
        tok = tok.strip()[:3]
        if tok not in _DAY_ABBR:
            sys.exit(
                f"unknown weekday '{tok}'. Use a comma list of sun,mon,tue,wed,thu,fri,sat "
                "(or weekdays / weekends / daily)."
            )
        wday[_DAY_ABBR.index(tok)] = 1
    if not any(wday):
        sys.exit("no weekdays selected")
    return wday


def format_days(wday: list[int]) -> str:
    if wday == [1] * 7:
        return "every day"
    if wday == [0, 1, 1, 1, 1, 1, 0]:
        return "weekdays"
    if wday == [1, 0, 0, 0, 0, 0, 1]:
        return "weekends"
    return ",".join(_DAY_ABBR[i] for i, v in enumerate(wday) if v)


def format_time(smin: int) -> str:
    return f"{smin // 60:02d}:{smin % 60:02d}"


def parse_hhmm(s: str) -> int:
    try:
        hh_s, mm_s = s.split(":")
        hh, mm = int(hh_s), int(mm_s)
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError
    except ValueError:
        sys.exit(f"bad time '{s}' — use 24-hour HH:MM (e.g. 08:00, 17:30)")
    return hh * 60 + mm


def build_schedule_rule(hhmm: str, action: str, days: str = "") -> dict[str, Any]:
    act = action.lower()
    if act not in ("on", "off"):
        sys.exit("action must be 'on' or 'off'")
    return {
        "name": "",
        "enable": 1,
        "wday": parse_days(days),
        "stime_opt": 0,
        "smin": parse_hhmm(hhmm),
        "sact": 1 if act == "on" else 0,
        "etime_opt": -1,
        "emin": 0,
        "eact": -1,
        "repeat": 1,
    }


def _get_rules(host: str, timeout: float = TIMEOUT) -> list[dict[str, Any]]:
    r = send(host, {"schedule": {"get_rules": {}}}, timeout=timeout)
    return r.get("schedule", {}).get("get_rules", {}).get("rule_list", [])


def cmd_schedule_list(host: str, timeout: float = TIMEOUT, as_json: bool = False) -> None:
    rules = _get_rules(host, timeout=timeout)
    if as_json:
        print(json.dumps(rules, indent=2))
        return
    if not rules:
        print("no schedule rules on this plug")
        return
    rows = sorted(rules, key=lambda r: r.get("smin", 0))
    print(f"{len(rows)} rule(s):")
    for r in rows:
        state = "ON " if r.get("sact") else "OFF"
        flag = "" if r.get("enable", 1) else "  (disabled)"
        print(
            f"  [{r.get('id')}]  {format_time(r.get('smin', 0))}  ->  {state}   "
            f"{format_days(r.get('wday', [1] * 7))}{flag}"
        )


def cmd_schedule_add(
    host: str, hhmm: str, action: str, days: str, timeout: float = TIMEOUT
) -> None:
    rule = build_schedule_rule(hhmm, action, days)
    r = send(host, {"schedule": {"add_rule": rule}}, timeout=timeout)
    sub = r.get("schedule", {}).get("add_rule", {})
    if sub.get("err_code", 0):
        sys.exit(
            f"add_rule failed at {host} (err {sub.get('err_code')}: {sub.get('err_msg')})"
        )
    rid = sub.get("id", "?")
    print(f"OK: added rule [{rid}]  {hhmm} -> {action.upper()}  {format_days(rule['wday'])}")


def cmd_schedule_del(host: str, rid: str, timeout: float = TIMEOUT) -> None:
    r = send(host, {"schedule": {"delete_rule": {"id": rid}}}, timeout=timeout)
    sub = r.get("schedule", {}).get("delete_rule", {})
    if sub.get("err_code", 0):
        sys.exit(
            f"delete_rule failed at {host} (err {sub.get('err_code')}: {sub.get('err_msg')})"
        )
    print(f"OK: deleted rule [{rid}]")


def cmd_schedule_clear(host: str, timeout: float = TIMEOUT) -> None:
    r = send(host, {"schedule": {"delete_all_rules": {}}}, timeout=timeout)
    sub = r.get("schedule", {}).get("delete_all_rules", {})
    if sub.get("err_code", 0):
        sys.exit(
            f"delete_all_rules failed at {host} (err {sub.get('err_code')}: {sub.get('err_msg')})"
        )
    print(f"OK: cleared all schedule rules on {host}")


def run_schedule(
    rest: list[str],
    hosts: dict[str, str],
    default_host: str | None,
    timeout: float = TIMEOUT,
    as_json: bool = False,
) -> None:
    sub = rest[0] if rest else "list"
    if sub not in ("list", "add", "del", "clear"):
        host = host_for(rest[0] if rest else None, hosts, default_host)
        cmd_schedule_list(host, timeout=timeout, as_json=as_json)
        return
    args = rest[1:]
    if sub == "list":
        cmd_schedule_list(
            host_for(args[0] if args else None, hosts, default_host),
            timeout=timeout,
            as_json=as_json,
        )
        return
    if sub == "add":
        if len(args) < 2:
            sys.exit("usage: kasa.py schedule add HH:MM on|off [days] [host]")
        hhmm, action = args[0], args[1].lower()
        days, host_arg = "", None
        for extra in args[2:]:
            if "." in extra or ":" in extra or extra.strip().lower() in hosts:
                host_arg = extra
            else:
                days = extra
        cmd_schedule_add(
            host_for(host_arg, hosts, default_host), hhmm, action, days, timeout=timeout
        )
        return
    if sub == "del":
        if not args:
            sys.exit("usage: kasa.py schedule del <rule-id> [host]")
        rid = args[0]
        host_arg = args[1] if len(args) > 1 else None
        cmd_schedule_del(host_for(host_arg, hosts, default_host), rid, timeout=timeout)
        return
    if sub == "clear":
        cmd_schedule_clear(
            host_for(args[0] if args else None, hosts, default_host), timeout=timeout
        )


def main() -> None:
    p = argparse.ArgumentParser(
        description="TP-Link Kasa local TCP:9999 smart plug + firmware schedule CLI."
    )
    p.add_argument(
        "command",
        nargs="?",
        default="status",
        choices=["status", "on", "off", "schedule"],
    )
    p.add_argument("args", nargs="*")
    p.add_argument("--config", help="path to JSON config file with host aliases")
    p.add_argument("--timeout", type=float, default=TIMEOUT)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()

    hosts, default_host = load_host_config(a.config)

    try:
        if a.command == "schedule":
            run_schedule(a.args, hosts, default_host, timeout=a.timeout, as_json=a.json)
            return
        host = host_for(a.args[0] if a.args else None, hosts, default_host)
        if a.command == "status":
            cmd_status(host, timeout=a.timeout, as_json=a.json)
        else:
            cmd_set(host, a.command == "on", timeout=a.timeout)
    except (socket.timeout, OSError) as e:
        sys.exit(f"network error reaching Kasa: {e}")


if __name__ == "__main__":
    main()
