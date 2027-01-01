#!/usr/bin/env python3
"""eisy.py — local Universal Devices eisy / ISY IoX REST API CLI with
allowlist-only read guard for off-limits devices.

Speaks exclusively to the controller's local IoX REST API (HTTPS basic/digest
auth) — never SSH. Device addresses (including Insteon addresses containing
spaces) are URL-encoded in every request path.

Off-limits safety guard (defense in depth):
  - Configured via EISY_OFF_LIMITS (comma-separated root node addresses),
    EISY_OFF_LIMITS_NAMES (comma-separated names), --off-limits flags, or
    `off_limits_roots` / `off_limits_names` in ~/.config/local-home-clis/eisy.json.
  - Dynamically expands root addresses via each node's `pnode` attribute from
    /rest/nodes so multi-endpoint Z-Wave/Insteon devices are covered completely.
  - Blocks scene commands (`on`/`off`/`dim`) if the target scene includes any
    off-limits member (fails closed if scene membership cannot be read).
  - Blocks program execution (`run`/`runThen`/`runElse`) if the program body
    references an off-limits root address (fails closed on read error).
  - Enforces an ALLOWLIST (not a blocklist) on `raw` paths targeting protected
    nodes: only read-only `QUERY` and `ST` calls with no query string pass;
    every other sub-path or command verb is refused.

Credentials & config (env vars override ~/.config/local-home-clis/eisy.json):
  EISY_HOST             Controller IP or LAN hostname
  EISY_PORT             HTTPS port (default: 8443)
  EISY_USER             IoX admin username
  EISY_PASS             IoX admin password
  EISY_OFF_LIMITS       Comma-separated protected root addresses
  EISY_OFF_LIMITS_NAMES Comma-separated protected device/scene names
  EISY_CA_CERT          Optional PEM CA bundle to verify TLS (default: LAN self-signed)

Pure Python 3.10+ stdlib.

Usage:
  eisy.py nodes                 inventory: every device + live state (default)
  eisy.py scenes                every scene (group) + member count
  eisy.py node <name-or-addr>   one device: full property detail
  eisy.py status                raw live status XML of every node
  eisy.py config                controller identity / firmware
  eisy.py on  <name-or-addr>    turn a device/scene ON   (DON)
  eisy.py off <name-or-addr>    turn a device/scene OFF  (DOF)
  eisy.py dim <name-or-addr> <pct>     set a dimmer to N% (DON/<level>)
  eisy.py program <id> <run|runThen|runElse|stop|enable|disable>
  eisy.py var <type> <id> [<value>]    read or set Integer(1)/State(2) variable
  eisy.py raw <rest-path>       GET /rest/<path> (subject to off-limits allowlist)
  Flags: --creds <path> · --off-limits <addr> · --json
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cred_store

TIMEOUT = 15

# Allowlisted read-only verbs on protected nodes. Everything else under
# nodes/<addr>/ (including /enable, /disable, /change, DON, DOF, RR, OL, etc.)
# is treated as mutating and refused.
READ_ONLY_CMDS = {"QUERY", "ST"}

ENV_MAP = {
    "host": "EISY_HOST",
    "port": "EISY_PORT",
    "username": "EISY_USER",
    "password": "EISY_PASS",
    "ca_cert": "EISY_CA_CERT",
}


# ---------- credentials & off-limits policy ----------

def load_creds(creds_path: str | Path | None = None) -> dict[str, str]:
    creds = cred_store.load_creds(
        "eisy", ENV_MAP, creds_path=creds_path, env_file_var="EISY_CREDS"
    )
    creds.setdefault("port", "8443")
    if not all(creds.get(k) for k in ("host", "username", "password")):
        sys.exit(
            "missing eisy credential(s) — set EISY_HOST/EISY_USER/EISY_PASS or "
            f"store them in {cred_store.default_creds_path('eisy')} (mode 0600)."
        )
    return creds


def load_off_limits(
    creds_path: str | Path | None = None,
    extra_roots: list[str] | None = None,
    extra_names: list[str] | None = None,
) -> tuple[set[str], set[str]]:
    """Return (off_limits_roots, off_limits_names_lower) from config, env, and CLI."""
    roots: set[str] = set()
    names: set[str] = set()
    cfg = cred_store.load_config_file(
        "eisy", creds_path=creds_path, env_file_var="EISY_CREDS"
    )

    def _add_list(target: set[str], raw: Any, lower: bool = False) -> None:
        if isinstance(raw, str):
            items = [x.strip() for x in raw.split(",") if x.strip()]
        elif isinstance(raw, list):
            items = [str(x).strip() for x in raw if str(x).strip()]
        else:
            items = []
        for item in items:
            target.add(item.lower() if lower else item)

    _add_list(roots, cfg.get("off_limits_roots", []), lower=False)
    _add_list(names, cfg.get("off_limits_names", []), lower=True)
    _add_list(roots, os.environ.get("EISY_OFF_LIMITS", ""), lower=False)
    _add_list(names, os.environ.get("EISY_OFF_LIMITS_NAMES", ""), lower=True)
    for item in extra_roots or []:
        _add_list(roots, item, lower=False)
    for item in extra_names or []:
        _add_list(names, item, lower=True)

    return roots, names


# ---------- REST client ----------

def _opener(creds: dict[str, str]):
    base = f"https://{creds['host']}:{creds['port']}"
    ca_cert = creds.get("ca_cert")
    if ca_cert:
        ctx = ssl.create_default_context(cafile=ca_cert)
    else:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    pm = urllib.request.HTTPPasswordMgrWithDefaultRealm()
    pm.add_password(None, base, creds["username"], creds["password"])
    opener = urllib.request.build_opener(
        urllib.request.HTTPBasicAuthHandler(pm),
        urllib.request.HTTPDigestAuthHandler(pm),
        urllib.request.HTTPSHandler(context=ctx),
    )
    return opener, base


def rest(creds: dict[str, str], path: str) -> bytes:
    """GET /rest/<path> and return raw bytes. Path segments must be pre-encoded."""
    opener, base = _opener(creds)
    url = f"{base}/rest/{path.lstrip('/')}"
    req = urllib.request.Request(url, headers={"User-Agent": "eisy.py"})
    with opener.open(req, timeout=TIMEOUT) as r:
        return r.read()


def rest_cmd(creds: dict[str, str], path: str) -> bytes:
    """Issue a REST command and verify <RestResponse succeeded=...>."""
    body = rest(creds, path)
    try:
        root = ET.fromstring(body)
        if (
            root.tag == "RestResponse"
            and (root.get("succeeded") or "").lower() == "false"
        ):
            st = root.findtext("status") or "?"
            sys.exit(f"eisy command rejected (status {st}): {body[:200]!r}")
    except ET.ParseError:
        pass
    return body


def _q(addr: str) -> str:
    return urllib.parse.quote(addr, safe="")


# ---------- XML parsing ----------

def parse_nodes_xml(body: bytes | str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = ET.fromstring(body)
    nodes, groups = [], []
    for n in root.findall("node"):
        nodes.append(
            {
                "address": (n.findtext("address") or "").strip(),
                "pnode": (n.findtext("pnode") or "").strip(),
                "name": (n.findtext("name") or "").strip(),
                "type": n.findtext("type"),
                "enabled": n.findtext("enabled"),
                "family": n.findtext("family"),
            }
        )
    for g in root.findall("group"):
        groups.append(
            {
                "address": (g.findtext("address") or "").strip(),
                "name": (g.findtext("name") or "").strip(),
                "members": len(g.findall(".//link")),
                "links": [(l.text or "").strip() for l in g.findall(".//link") if (l.text or "").strip()],
            }
        )
    return nodes, groups


def parse_status_xml(body: bytes | str) -> dict[str, list[dict[str, Any]]]:
    root = ET.fromstring(body)
    st: dict[str, list[dict[str, Any]]] = {}
    for n in root.findall("node"):
        node_id = n.get("id")
        if node_id is None:
            continue
        st[node_id] = [
            {
                "id": p.get("id"),
                "value": p.get("value"),
                "formatted": p.get("formatted"),
                "uom": p.get("uom"),
            }
            for p in n.findall("property")
        ]
    return st


def get_nodes(creds: dict[str, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return parse_nodes_xml(rest(creds, "nodes"))


def get_status(creds: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    return parse_status_xml(rest(creds, "status"))


def _state_str(props: list[dict[str, Any]]) -> str:
    if not props:
        return "—"
    main = next((p for p in props if p["id"] == "ST"), props[0])
    return main.get("formatted") or main.get("value") or "—"


def resolve(
    creds: dict[str, str], ident: str, kinds: tuple[str, ...] = ("node", "scene")
) -> tuple[str, dict[str, Any]]:
    nodes, groups = get_nodes(creds)
    candidates = (
        ([("node", n) for n in nodes] if "node" in kinds else [])
        + ([("scene", g) for g in groups] if "scene" in kinds else [])
    )
    want = ident.strip().lower()
    exact = [(k, x) for k, x in candidates if (x["address"] or "").lower() == want]
    if exact:
        return exact[0]
    hits = [(k, x) for k, x in candidates if want in (x["name"] or "").lower()]
    if not hits:
        sys.exit(f"no node/scene matching '{ident}'.")
    if len(hits) > 1:
        sys.exit(
            f"'{ident}' matches several: "
            + ", ".join(f"{x['name']} [{x['address']}]" for _, x in hits)
        )
    return hits[0]


# ---------- off-limits defense-in-depth guard ----------

def _off_limits_addrs(
    creds: dict[str, str] | None, off_limits_roots: set[str]
) -> set[str]:
    """Expand root addresses to every node on the same physical device via `pnode`."""
    addrs = {r.strip() for r in off_limits_roots if r.strip()}
    if not addrs or creds is None:
        return addrs
    roots_upper = {a.upper() for a in addrs}
    try:
        root = ET.fromstring(rest(creds, "nodes"))
    except Exception:
        return addrs
    for n in root.iter("node"):
        pnode = (n.findtext("pnode") or "").strip()
        addr = (n.findtext("address") or "").strip()
        if pnode.upper() in roots_upper and addr:
            addrs.add(addr)
    return addrs


def _scene_has_off_limits(
    creds: dict[str, str], addr: str, off_limits_roots: set[str]
) -> bool:
    """True when scene *addr* contains any member belonging to an off-limits device."""
    if not off_limits_roots:
        return False
    blocked = {a.upper() for a in _off_limits_addrs(creds, off_limits_roots)}
    try:
        root = ET.fromstring(rest(creds, "nodes"))
    except Exception:
        return True  # fail closed if hub membership cannot be verified
    for g in root.findall("group"):
        if (g.findtext("address") or "").strip().upper() != addr.strip().upper():
            continue
        for link in g.iter("link"):
            if (link.text or "").strip().upper() in blocked:
                return True
    return False


def guard(
    kind: str,
    item: dict[str, Any],
    creds: dict[str, str] | None = None,
    off_limits_roots: set[str] | None = None,
    off_limits_names: set[str] | None = None,
) -> None:
    roots = off_limits_roots or set()
    names = off_limits_names or set()
    if not roots and not names:
        return
    addr = (item.get("address") or "").strip()
    blocked = _off_limits_addrs(creds, roots) if creds is not None else set(roots)
    if kind == "scene" and creds is not None and _scene_has_off_limits(creds, addr, roots):
        sys.exit(
            f"REFUSED: scene '{item['name']}' [{addr}] contains an off-limits node — "
            "a scene command would reach it. Control other members individually."
        )
    if (
        addr.upper() in {a.upper() for a in blocked}
        or (item.get("name") or "").strip().lower() in names
    ):
        sys.exit(
            f"REFUSED: {kind} '{item['name']}' [{item['address']}] is off-limits for "
            "control. Reads are allowed."
        )


def guard_raw_path(
    path: str,
    creds: dict[str, str] | None = None,
    off_limits_roots: set[str] | None = None,
) -> None:
    """Allowlist-only guard for `raw` paths targeting protected nodes or scenes.

    IoX commands are HTTP GETs, so `raw nodes/<addr>/cmd/DOF` is a live write.
    For any protected node, only explicit read verbs (QUERY, ST) with no query
    string are allowed; all other verbs and sub-paths are refused.
    """
    roots = off_limits_roots or set()
    if not roots:
        return
    raw = path.strip()
    qpos = raw.find("?")
    qtail = raw[qpos:] if qpos >= 0 else ""
    raw = raw[:qpos] if qpos >= 0 else raw
    decoded = urllib.parse.unquote(raw)
    parts = [seg for seg in decoded.strip("/").split("/") if seg]
    if parts and parts[0].lower() == "rest":
        parts = parts[1:]
    if len(parts) < 2:
        return

    head = parts[0].lower()
    if head == "programs" and len(parts) >= 3:
        pid, action = parts[1], parts[2]
        if action in {"run", "runThen", "runElse"} and creds is not None:
            if _program_touches_off_limits(creds, pid, roots):
                sys.exit(
                    f"REFUSED: raw path '{path}' would execute program {pid}, "
                    "which references an off-limits device."
                )
        return

    if head != "nodes":
        return

    addr = parts[1]
    blocked = {a.upper() for a in _off_limits_addrs(creds, roots)}
    is_protected_node = addr.upper() in blocked
    is_protected_scene = (
        not is_protected_node
        and creds is not None
        and _scene_has_off_limits(creds, addr, roots)
    )
    if not (is_protected_node or is_protected_scene):
        return

    is_read = (
        len(parts) >= 4
        and parts[2].lower() == "cmd"
        and parts[3].upper() in READ_ONLY_CMDS
        and not qtail
    ) or (
        len(parts) == 3
        and parts[2].upper() in READ_ONLY_CMDS
        and not qtail
    )
    if is_read:
        return

    sys.exit(
        f"REFUSED: raw path '{path}' would mutate protected address [{addr}]. "
        f"Allowed read verbs: {', '.join(sorted(READ_ONLY_CMDS))}."
    )


def _program_touches_off_limits(
    creds: dict[str, str], pid: str, off_limits_roots: set[str]
) -> bool:
    """True when IoX program *pid*'s XML body references an off-limits root."""
    if not off_limits_roots:
        return False
    blocked = {a.upper() for a in _off_limits_addrs(creds, off_limits_roots)}
    roots = {a.split("_")[0].upper() for a in blocked} | blocked
    try:
        body = rest(creds, f"programs/{_q(pid)}?subfolders=true")
    except Exception:
        return True  # fail closed if body cannot be inspected
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body)
    up = text.upper()
    return any(r in up for r in roots)


# ---------- commands ----------

def cmd_nodes(creds: dict[str, str], as_json: bool) -> None:
    nodes, groups = get_nodes(creds)
    st = get_status(creds)
    if as_json:
        for n in nodes:
            n["state"] = _state_str(st.get(n["address"], []))
        print(json.dumps({"nodes": nodes, "scenes": groups}, indent=2))
        return
    print(f"eisy devices ({len(nodes)}):")
    for n in sorted(nodes, key=lambda x: (x["name"] or "").lower()):
        flag = "" if n["enabled"] in ("true", None) else " [disabled]"
        print(
            f"  {(n['name'] or '?')[:32]:32} {_state_str(st.get(n['address'], [])):>10}  "
            f"[{n['address']}]{flag}"
        )
    print(f"\nscenes ({len(groups)}):")
    for g in sorted(groups, key=lambda x: (x["name"] or "").lower()):
        print(f"  {(g['name'] or '?')[:32]:32}  {g['members']} members  [{g['address']}]")


def cmd_scenes(creds: dict[str, str], as_json: bool) -> None:
    _, groups = get_nodes(creds)
    if as_json:
        print(json.dumps(groups, indent=2))
        return
    print(f"eisy scenes ({len(groups)}):")
    for g in sorted(groups, key=lambda x: (x["name"] or "").lower()):
        print(f"  {(g['name'] or '?')[:32]:32}  {g['members']} members  [{g['address']}]")


def cmd_node(creds: dict[str, str], ident: str, as_json: bool) -> None:
    kind, item = resolve(creds, ident)
    st = get_status(creds).get(item["address"], [])
    if as_json:
        print(json.dumps({**item, "kind": kind, "properties": st}, indent=2))
        return
    print(f"{item['name']} [{item['address']}] ({kind})")
    for p in st:
        print(
            f"  {p['id']:6} = {p.get('formatted') or p.get('value')}  "
            f"(raw {p.get('value')}, uom {p.get('uom')})"
        )


def cmd_onoff(
    creds: dict[str, str],
    ident: str,
    on: bool,
    level: int | None = None,
    off_limits_roots: set[str] | None = None,
    off_limits_names: set[str] | None = None,
) -> None:
    kind, item = resolve(creds, ident)
    guard(kind, item, creds, off_limits_roots, off_limits_names)
    cmd = "DON" if on else "DOF"
    path = f"nodes/{_q(item['address'])}/cmd/{cmd}"
    if on and level is not None:
        path += f"/{level}"
    rest_cmd(creds, path)
    extra = f" → {int(round(level / 255 * 100))}%" if (on and level is not None) else ""
    print(f"OK: {kind} '{item['name']}' [{item['address']}] {'ON' if on else 'OFF'}{extra}")


def cmd_program(
    creds: dict[str, str],
    pid: str,
    action: str,
    off_limits_roots: set[str] | None = None,
) -> None:
    valid = {"run", "runThen", "runElse", "stop", "enable", "disable"}
    if action not in valid:
        sys.exit(f"program action must be one of: {', '.join(sorted(valid))}")
    roots = off_limits_roots or set()
    if action in {"run", "runThen", "runElse"} and _program_touches_off_limits(
        creds, pid, roots
    ):
        sys.exit(
            f"REFUSED: program {pid} references an off-limits device and running it "
            "could mutate that device. `stop`/`enable`/`disable` remain allowed."
        )
    rest_cmd(creds, f"programs/{_q(pid)}/{action}")
    print(f"OK: program {pid} {action}")


def cmd_var(
    creds: dict[str, str],
    vtype: str,
    vid: str,
    value: str | None,
    has_off_limits: bool = False,
) -> None:
    if value is None:
        root = ET.fromstring(rest(creds, f"vars/get/{_q(vtype)}/{_q(vid)}"))
        val = root.findtext("val")
        init = root.findtext("init")
        print(f"var type {vtype} id {vid}: value={val} init={init}")
    else:
        if has_off_limits:
            sys.stderr.write(
                "[eisy] note: setting a variable can indirectly trigger a program; "
                "this guard does not statically trace variable-driven programs.\n"
            )
        rest_cmd(creds, f"vars/set/{_q(vtype)}/{_q(vid)}/{_q(value)}")
        print(f"OK: var type {vtype} id {vid} → {value}")


def cmd_config(creds: dict[str, str]) -> None:
    root = ET.fromstring(rest(creds, "config"))

    def t(tag: str) -> str | None:
        e = root.find(tag)
        return e.text if e is not None else None

    print("eisy / IoX controller:")
    for label, tag in [
        ("product", "product/desc"),
        ("platform", "platform"),
        ("app", "app"),
        ("app_version", "app_full_version"),
        ("build", "build_timestamp"),
    ]:
        v = t(tag)
        if v:
            print(f"  {label:12} {v}")
    fw = root.findtext("app_version") or root.findtext("./product/id")
    if fw:
        print(f"  firmware     {fw}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Universal Devices eisy / ISY IoX local REST API CLI."
    )
    p.add_argument(
        "command",
        nargs="?",
        default="nodes",
        choices=[
            "nodes",
            "scenes",
            "node",
            "status",
            "config",
            "on",
            "off",
            "dim",
            "program",
            "var",
            "raw",
        ],
    )
    p.add_argument("args", nargs="*")
    p.add_argument("--creds", help="path to 0600 eisy credentials/config JSON")
    p.add_argument(
        "--off-limits",
        action="append",
        help="protected root node address (repeatable or comma-separated)",
    )
    p.add_argument(
        "--off-limits-name",
        action="append",
        help="protected device/scene name (repeatable or comma-separated)",
    )
    p.add_argument("--json", action="store_true")
    a = p.parse_args()

    creds = load_creds(a.creds)
    off_roots, off_names = load_off_limits(a.creds, a.off_limits, a.off_limits_name)

    try:
        if a.command == "nodes":
            cmd_nodes(creds, a.json)
        elif a.command == "scenes":
            cmd_scenes(creds, a.json)
        elif a.command == "node":
            if not a.args:
                p.error("node requires a name or address")
            cmd_node(creds, a.args[0], a.json)
        elif a.command == "status":
            print(rest(creds, "status").decode("utf-8", "replace"))
        elif a.command == "config":
            cmd_config(creds)
        elif a.command in ("on", "off"):
            if not a.args:
                p.error(f"{a.command} requires a device/scene name or address")
            cmd_onoff(creds, a.args[0], a.command == "on", None, off_roots, off_names)
        elif a.command == "dim":
            if len(a.args) < 2:
                p.error("dim requires: <name-or-addr> <percent>")
            pct = max(0.0, min(100.0, float(a.args[1])))
            cmd_onoff(
                creds,
                a.args[0],
                True,
                level=int(round(pct / 100 * 255)),
                off_limits_roots=off_roots,
                off_limits_names=off_names,
            )
        elif a.command == "program":
            if len(a.args) < 2:
                p.error("program requires: <id> <run|runThen|runElse|stop|enable|disable>")
            cmd_program(creds, a.args[0], a.args[1], off_roots)
        elif a.command == "var":
            if len(a.args) < 2:
                p.error("var requires: <type> <id> [<value>]")
            cmd_var(
                creds,
                a.args[0],
                a.args[1],
                a.args[2] if len(a.args) > 2 else None,
                has_off_limits=bool(off_roots or off_names),
            )
        elif a.command == "raw":
            if not a.args:
                p.error("raw requires a /rest/ path, e.g. raw nodes")
            guard_raw_path(a.args[0], creds, off_roots)
            print(rest(creds, a.args[0]).decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        if e.code == 401:
            sys.exit("eisy auth failed (401) — verify IoX username and password.")
        sys.exit(f"eisy REST HTTP {e.code}: {body[:300]}")
    except urllib.error.URLError as e:
        sys.exit(f"network error reaching eisy at {creds['host']}:{creds['port']}: {e}")


if __name__ == "__main__":
    main()
