#!/usr/bin/env python3
"""Universal, benchmark-agnostic pre-benchmark preflight & signed launch receipt gate.

Implements the mechanical checks for `CHECKLIST.md` with zero hardcoded ports,
datasets, models, or hostnames:
  - Create a signed launch receipt beside the run output:
      python3 bench_preflight.py \\
        --out <run_dir>/launch_record.json \\
        --runner <runner.py> [--runner <helper.py> ...] \\
        [--endpoint <http://host:port/metrics>] \\
        [--health-cmd "<cmd>"] \\
        [--repo <dir>] \\
        --smoke-artifact <path> [--smoke-artifact <path> ...] \\
        --server-snapshot "<live binary/model/memory/headroom summary>" \\
        --truncation-audit "<verdict covering all scanner hits>" \\
        --grader-control "<pos + neg control & isolation summary>" \\
        --design "<pre-registered revision, arm contrast, primary outcome>" \\
        --reader-schedule "<armed 5/10/15m live transcript reader mechanism>" \\
        --code-author "<who wrote it>" --reviewer "<someone else>" \\
        --reviewed-commit <sha> --review-record "<PR/issue/doc ref, findings and resolution>" \\
        --stage-counts <smoke_stage_counts.json> \\
        --signed-by "<reviewer>"
    --stage-counts file: {"<stage the design names>": {"ran": 2, "errors": 0}, ...}.
    Every stage needs ran >= 1 and errors == 0. Every --runner file, and every
    module it imports from its own directory (followed recursively), must match
    --reviewed-commit byte for byte. Sign on the machine that will run, in a
    clone that holds that commit. Imports found neither there nor in the
    standard library (external packages, other directories) are NOT compared or
    hashed: they are printed and listed in the receipt as "unchecked_imports".
    Dynamic imports are not seen statically.
    LIMIT: the signer supplies the stage list and counts; this script cannot
    detect an omitted stage or an error silently swallowed by the runner.
  - Verify a fresh, complete receipt at launcher startup (1-line hard gate):
      python3 bench_preflight.py --verify <run_dir>/launch_record.json [--max-age-hours 12]
  - Audit runner file(s) alone (read-only truncation scan):
      python3 bench_preflight.py --scan-only --runner <runner.py>

Performs only deterministic plumbing checks (file existence, JSON/Prometheus
active-request counters, subprocess exit codes, git commit SHA verification,
static slice/truncation pattern listing for inspection, and schema/freshness
validation). Never judges prose quality.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2  # v2 adds code_review, stage_counts, and runner_sha256

# Deterministic static scan for common silent-truncation / position-slice sites on runner paths.
# Lists matches for mandatory inspection; does NOT auto-pass or judge whether a slice is safe.
TRUNCATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("truncate_ident", re.compile(r"\btruncat\w*\b", re.IGNORECASE)),
    ("max_chars_or_len", re.compile(r"\b(?:max_chars|max_len|max_output|char_limit|clip_len|output_cap)\b", re.IGNORECASE)),
    ("head_slice", re.compile(r"\[\s*:\s*(?:\d{2,}|[A-Z][A-Z0-9_]{2,})\s*\]")),
    ("tail_slice", re.compile(r"\[\s*-\s*(?:\d{2,}|[A-Z][A-Z0-9_]{2,})\s*:\s*\]")),
]

REQUIRED_RECEIPT_FIELDS = (
    "schema_version",
    "created_at_utc",
    "signed_by",
    "repo",
    "server_snapshot",
    "smoke_artifacts",
    "truncation_audit",
    "grader_control",
    "design",
    "reader_schedule",
    "code_review",
    "stage_counts",
    "runner_sha256",
)


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def with_local_imports(runners: list[str]) -> tuple[list[Path], list[str]]:
    """Return (runner files plus same-directory imported modules recursively, unchecked imports)."""
    unchecked: set[str] = set()
    todo = [Path(r).expanduser().resolve() for r in runners]
    seen: list[Path] = []
    while todo:
        f = todo.pop(0)
        if f in seen or not f.is_file():
            continue  # missing --runner is reported explicitly by the caller
        seen.append(f)
        if f.suffix != ".py":
            continue
        names: set[str] = set()
        for node in ast.walk(ast.parse(f.read_bytes(), filename=str(f))):
            if isinstance(node, ast.Import):
                names.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.update([node.module] if node.module else [a.name for a in node.names])
        for n in sorted(names):
            cand = f.parent / (n.split(".")[0] + ".py")
            if cand.is_file():
                todo.append(cand.resolve())
            elif n.split(".")[0] not in sys.stdlib_module_names:
                unchecked.add(n)
    return seen, sorted(unchecked)


def check_reviewed_commit(files: list[Path], commit: str) -> tuple[str, list[str]]:
    """Return (full_sha, errors): an error for each file absent from `commit` or differing on disk."""
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", commit):
        return "", [f"--reviewed-commit must be a commit sha, not a name that can move: {commit!r}"]
    full, errors = "", []
    for f in files:
        git = ["git", "-C", str(f.parent)]
        try:
            sha = subprocess.run(
                git + ["rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if sha.returncode != 0:
                errors.append(
                    f"reviewed commit {commit} not found in the repo holding {f} (fetch it, or not a git repo)"
                )
                continue
            full = sha.stdout.strip()
            if not full.startswith(commit.lower()):
                return "", [f"--reviewed-commit {commit} is a branch or tag name, not a sha"]
            blob = subprocess.run(git + ["show", f"{full}:./{f.name}"], capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"cannot read {f} at reviewed commit {commit}: {exc}")
            continue
        if blob.returncode != 0:
            errors.append(f"{f} is not in reviewed commit {commit}")
        elif blob.stdout != f.read_bytes():
            errors.append(f"{f} differs from reviewed commit {commit}: review the change, then sign")
    return full, errors


def check_reviewer(author: str, reviewer: str) -> list[str]:
    """Ensure the code reviewer is distinct from the code author."""
    if reviewer.strip().lower() == author.strip().lower():
        return [f"reviewer must not be the code author ({author.strip()})"]
    return []


def check_stage_counts(counts: Any) -> list[str]:
    """Return errors unless every named stage ran at least once with zero errors."""
    if not isinstance(counts, dict) or not counts:
        return ["stage counts must be a non-empty JSON object: {stage: {ran: N, errors: N}}"]
    errors: list[str] = []
    for stage, row in counts.items():
        ran = row.get("ran") if isinstance(row, dict) else None
        errs = row.get("errors") if isinstance(row, dict) else None
        if type(ran) is not int or type(errs) is not int or ran < 0 or errs < 0:
            errors.append(f"stage '{stage}' needs whole-number 'ran' and 'errors' counts")
        elif ran < 1:
            errors.append(f"stage '{stage}' never ran in the smoke")
        elif errs > 0:
            errors.append(f"stage '{stage}' had {errs} error(s) in the smoke")
    return errors


def scan_truncation(paths: list[str]) -> list[dict[str, Any]]:
    """Return every non-comment line matching a truncation/slice pattern across the given files."""
    hits: list[dict[str, Any]] = []
    for raw_path in paths:
        p = Path(raw_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"runner file not found: {raw_path}")
        text = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            matched_kinds = [name for name, pat in TRUNCATION_PATTERNS if pat.search(line)]
            if matched_kinds:
                hits.append({
                    "file": str(p),
                    "line": lineno,
                    "kinds": matched_kinds,
                    "text": stripped[:200],
                })
    return hits


def _extract_activity_counters(payload: Any) -> dict[str, float]:
    """Recursively find active/running/queued numeric counters in an arbitrary JSON metrics payload."""
    found: dict[str, float] = {}
    activity_keys = {
        "active",
        "running",
        "num_running",
        "num_requests_running",
        "queue_depth",
        "queued",
        "waiting",
        "num_waiting",
        "num_requests_waiting",
        "in_flight",
        "inflight",
    }

    def walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                key_path = f"{prefix}.{k}" if prefix else str(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if str(k).lower() in activity_keys:
                        found[key_path] = float(v)
                elif isinstance(v, (dict, list)):
                    walk(v, key_path)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                if isinstance(item, (dict, list)):
                    walk(item, f"{prefix}[{idx}]")

    walk(payload)
    return found


def _extract_prometheus_activity(text: str) -> dict[str, float]:
    """Find standard running/waiting/queued gauges in Prometheus text exposition format."""
    found: dict[str, float] = {}
    pat = re.compile(
        r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$"
    )
    key_re = re.compile(r"(?:running|waiting|queued|queue_depth|in_flight|active_requests)", re.IGNORECASE)
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = pat.match(s)
        if m and key_re.search(m.group(1)):
            found[m.group(1)] = float(m.group(2))
    return found


def probe_endpoint(url: str, timeout: float = 5.0) -> dict[str, Any]:
    """Fetch a live inference/metrics endpoint and extract any active/queued counters."""
    req = urllib.request.Request(url, headers={"User-Agent": "bench-preflight/2"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            body = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"url": url, "ok": False, "error": str(exc), "activity": {}}

    activity: dict[str, float] = {}
    parsed_kind = "text"
    watcher_held: bool | None = None
    try:
        data = json.loads(body)
        parsed_kind = "json"
        activity = _extract_activity_counters(data)
        if isinstance(data, dict) and "watcher_held" in data:
            watcher_held = bool(data["watcher_held"])
    except json.JSONDecodeError:
        activity = _extract_prometheus_activity(body)

    busy = {k: v for k, v in activity.items() if v > 0}
    out_probe: dict[str, Any] = {
        "url": url,
        "ok": 200 <= status < 300,
        "status": status,
        "kind": parsed_kind,
        "activity": activity,
        "busy": busy,
        "preview": body[:600],
    }
    if watcher_held is not None:
        out_probe["watcher_held"] = watcher_held
    return out_probe


def run_health_cmd(cmd: str, timeout: float = 30.0) -> dict[str, Any]:
    """Execute a caller-supplied health check command and capture its exit code and output."""
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": cmd,
            "ok": False,
            "returncode": -1,
            "error": f"timeout after {timeout}s",
            "stdout": "",
            "stderr": str(exc),
        }
    return {
        "cmd": cmd,
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "").strip()[:2000],
        "stderr": (proc.stderr or "").strip()[:1000],
    }


def capture_repo_state(repo_dir: str) -> dict[str, Any]:
    """Capture git HEAD SHA and dirty-file count for the target repository (never mutates)."""
    p = Path(repo_dir).expanduser().resolve()
    info: dict[str, Any] = {"path": str(p), "git_sha": None, "dirty_count": None}
    if not p.exists():
        info["error"] = f"repo path does not exist: {p}"
        return info
    try:
        sha = subprocess.run(
            ["git", "-C", str(p), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if sha.returncode == 0:
            info["git_sha"] = sha.stdout.strip()
        st = subprocess.run(
            ["git", "-C", str(p), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0:
            lines = [ln for ln in st.stdout.splitlines() if ln.strip()]
            info["dirty_count"] = len(lines)
    except OSError as exc:
        info["error"] = str(exc)
    return info


def verify_receipt(path: str, max_age_hours: float = 12.0) -> tuple[bool, list[str]]:
    """Validate that a launch receipt exists, is fresh, is untampered, and matches disk state."""
    errors: list[str] = []
    p = Path(path).expanduser()
    if not p.is_file():
        return False, [f"launch receipt not found: {p}"]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"invalid JSON in {p}: {exc}"]
    if not isinstance(data, dict):
        return False, [f"launch receipt root must be a JSON object: {p}"]

    ver = data.get("schema_version")
    if type(ver) is not int or ver < SCHEMA_VERSION:
        return False, [
            f"receipt uses outdated schema {ver!r} (need {SCHEMA_VERSION}): "
            "record independent code review, stage counts, and runner hashes, then re-sign"
        ]

    for key in REQUIRED_RECEIPT_FIELDS:
        val = data.get(key)
        if val is None or (isinstance(val, str) and not val.strip()) or (isinstance(val, list) and len(val) == 0):
            errors.append(f"missing or empty required field: {key}")

    ts_raw = data.get("created_at_utc")
    if isinstance(ts_raw, str) and ts_raw.strip():
        try:
            created = dt.datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
            age_h = (_utc_now() - created).total_seconds() / 3600.0
            if age_h < -0.25:
                errors.append(f"receipt timestamp is in the future: {ts_raw}")
            elif max_age_hours > 0 and age_h > max_age_hours:
                errors.append(f"receipt is stale ({age_h:.2f}h old > {max_age_hours}h limit)")
        except ValueError as exc:
            errors.append(f"invalid created_at_utc '{ts_raw}': {exc}")

    smoke = data.get("smoke_artifacts") or []
    if isinstance(smoke, list):
        for item in smoke:
            sp = Path(str(item)).expanduser()
            if not sp.exists():
                errors.append(f"smoke artifact missing on disk: {sp}")

    hashes = data.get("runner_sha256")
    if not isinstance(hashes, dict) or not hashes:
        errors.append("runner_sha256 must map each reviewed file to its hash")
    else:
        for runner_path, want in hashes.items():
            rp = Path(runner_path)
            if not rp.is_file():
                errors.append(f"reviewed file missing on disk (sign on the machine that runs): {rp}")
            elif _sha256(rp) != want:
                errors.append(f"code changed since it was reviewed and signed: {rp} (review the change, then re-sign)")

    review = data.get("code_review")
    if not isinstance(review, dict) or not all(
        isinstance(review.get(k), str) and review[k].strip() for k in ("author", "reviewer", "commit", "record")
    ):
        errors.append("code_review needs author, reviewer, commit and record")
    else:
        errors.extend(check_reviewer(review["author"], review["reviewer"]))
    errors.extend(check_stage_counts(data.get("stage_counts")))

    ep = data.get("endpoint_probe")
    if isinstance(ep, dict):
        if not ep.get("ok"):
            errors.append(f"endpoint probe failed: {ep.get('error') or ep.get('status')}")
        if ep.get("busy") and not data.get("allow_busy"):
            errors.append(f"endpoint was NOT idle: {ep['busy']}")
        if ep.get("watcher_held") is False and not data.get("allow_busy"):
            errors.append("endpoint reported watcher_held=False without --allow-busy")

    hc = data.get("health_check")
    if isinstance(hc, dict) and not hc.get("ok"):
        errors.append(f"health check failed (rc={hc.get('returncode')})")

    return len(errors) == 0, errors


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Universal pre-benchmark preflight & signed launch receipt gate (see CHECKLIST.md)."
    )
    ap.add_argument("--verify", metavar="RECEIPT_JSON", help="Verify an existing launch receipt and exit 0/1.")
    ap.add_argument(
        "--max-age-hours",
        type=float,
        default=12.0,
        help="Freshness window for --verify (default 12h; <=0 disables).",
    )
    ap.add_argument(
        "--scan-only",
        action="store_true",
        help="Only scan --runner file(s) for truncation/slice sites and print hits.",
    )

    ap.add_argument("--out", help="Output path for signed launch receipt JSON (e.g. <run_dir>/launch_record.json).")
    ap.add_argument(
        "--runner",
        action="append",
        default=[],
        help="Runner/helper source file(s) to hash against --reviewed-commit and scan for truncation (repeatable).",
    )
    ap.add_argument(
        "--endpoint",
        default="",
        help="Optional live inference/metrics URL to verify idle state and capture telemetry.",
    )
    ap.add_argument(
        "--allow-busy",
        action="store_true",
        help="Explicitly allow non-zero active/queued counters on --endpoint (recorded in receipt).",
    )
    ap.add_argument(
        "--health-cmd",
        default="",
        help="Optional shell command to verify engine/host health (fails closed on rc != 0).",
    )
    ap.add_argument(
        "--repo",
        default=".",
        help="Target repository directory whose git SHA is recorded (default '.').",
    )

    ap.add_argument(
        "--smoke-artifact",
        action="append",
        default=[],
        help="Path(s) to real 2-item smoke artifact/log inspected verbatim (must exist on disk).",
    )
    ap.add_argument(
        "--server-snapshot",
        default="",
        help="Live server snapshot (binary/commit, model/weights, memory, context/cache headroom).",
    )
    ap.add_argument(
        "--truncation-audit",
        default="",
        help="Explicit verdict confirming all runner slice/truncation sites were inspected.",
    )
    ap.add_argument(
        "--grader-control",
        default="",
        help="Grader positive+negative control, exit-code check, and isolation verification.",
    )
    ap.add_argument(
        "--design",
        default="",
        help="Pre-registered revision, arm contrast, primary outcome, and repeat-arm note if applicable.",
    )
    ap.add_argument(
        "--reader-schedule",
        default="",
        help="Armed 5/10/15m live transcript reader mechanism (scheduled BEFORE launch returns).",
    )
    ap.add_argument("--code-author", default="", help="Who wrote the runner/harness code.")
    ap.add_argument("--reviewer", default="", help="Who reviewed it; must not be the author.")
    ap.add_argument(
        "--reviewed-commit",
        default="",
        help="Commit SHA the reviewer read; every --runner file and its local imports must match it.",
    )
    ap.add_argument(
        "--review-record",
        default="",
        help="Review reference (PR, issue, commit, or doc path) and resolution of each finding.",
    )
    ap.add_argument(
        "--stage-counts",
        default="",
        help="JSON file of smoke counts per stage: {stage: {ran: N, errors: N}}.",
    )
    ap.add_argument(
        "--signed-by",
        default="",
        help="Lead engineer or reviewer signing this launch receipt (never an autonomous self-gating worker).",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.verify:
        ok, errs = verify_receipt(args.verify, max_age_hours=args.max_age_hours)
        if ok:
            print(f"PREFLIGHT VERIFY PASS: {args.verify}")
            return 0
        print(f"PREFLIGHT VERIFY FAIL: {args.verify}", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    if args.scan_only:
        if not args.runner:
            print("ERROR: --scan-only requires at least one --runner <path>", file=sys.stderr)
            return 2
        try:
            hits = scan_truncation(args.runner)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(f"truncation_scan: {len(hits)} hit(s) across {len(args.runner)} file(s)")
        for h in hits:
            print(f"  {h['file']}:{h['line']} [{','.join(h['kinds'])}] {h['text']}")
        return 0

    failures: list[str] = []
    if not args.out:
        failures.append("--out <launch_record.json> is required")
    for flag, val in (
        ("--signed-by", args.signed_by),
        ("--grader-control", args.grader_control),
        ("--design", args.design),
        ("--reader-schedule", args.reader_schedule),
        ("--truncation-audit", args.truncation_audit),
        ("--code-author", args.code_author),
        ("--reviewer", args.reviewer),
        ("--reviewed-commit", args.reviewed_commit),
        ("--review-record", args.review_record),
        ("--stage-counts", args.stage_counts),
    ):
        if not val.strip():
            failures.append(f"{flag} is required and must be non-empty")

    if not args.smoke_artifact:
        failures.append("at least one --smoke-artifact <path> is required (real 2-item smoke)")
    else:
        for sp in args.smoke_artifact:
            if not Path(sp).expanduser().exists():
                failures.append(f"--smoke-artifact does not exist on disk: {sp}")

    if args.reviewer.strip():
        failures.extend(check_reviewer(args.code_author, args.reviewer))
    reviewed_files: list[Path] = []
    unchecked_imports: list[str] = []
    full_sha = ""
    if not args.runner:
        failures.append("at least one --runner <path> is required (the reviewed code)")
    else:
        try:
            reviewed_files, unchecked_imports = with_local_imports(args.runner)
        except (SyntaxError, ValueError) as exc:
            failures.append(f"cannot parse runner code: {exc}")
        if reviewed_files and args.reviewed_commit.strip():
            full_sha, errs = check_reviewed_commit(reviewed_files, args.reviewed_commit.strip())
            failures.extend(errs)

    stage_counts: Any = None
    if args.stage_counts.strip():
        try:
            stage_counts = json.loads(Path(args.stage_counts).expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            failures.append(f"--stage-counts unreadable: {exc}")
        else:
            failures.extend(check_stage_counts(stage_counts))

    trunc_hits: list[dict[str, Any]] = []
    if args.runner:
        missing_runners = [r for r in args.runner if not Path(r).expanduser().is_file()]
        for missing in missing_runners:
            failures.append(f"runner file not found: {missing}")
        scan_targets = (
            [str(f) for f in reviewed_files]
            if reviewed_files
            else [r for r in args.runner if Path(r).expanduser().is_file()]
        )
        if scan_targets:
            trunc_hits = scan_truncation(scan_targets)

    ep_probe: dict[str, Any] | None = None
    if args.endpoint:
        ep_probe = probe_endpoint(args.endpoint)
        if not ep_probe.get("ok"):
            failures.append(f"--endpoint failed: {ep_probe.get('error') or ep_probe.get('status')}")
        elif ep_probe.get("busy") and not args.allow_busy:
            failures.append(f"--endpoint is NOT idle (use --allow-busy only if intentional): {ep_probe['busy']}")
        elif ep_probe.get("watcher_held") is False and not args.allow_busy:
            failures.append(
                "--endpoint reports watcher_held=False (background watchers are active and may contaminate "
                "benchmarks; pause background watchers first, or pass --allow-busy)"
            )

    health: dict[str, Any] | None = None
    if args.health_cmd:
        health = run_health_cmd(args.health_cmd)
        if not health.get("ok"):
            failures.append(
                f"--health-cmd failed (rc={health.get('returncode')}): {health.get('stderr') or health.get('stdout')}"
            )

    server_snapshot = args.server_snapshot.strip()
    if not server_snapshot:
        if ep_probe and ep_probe.get("ok"):
            server_snapshot = f"endpoint={args.endpoint} status={ep_probe.get('status')} activity={ep_probe.get('activity')}"
        elif health and health.get("ok"):
            server_snapshot = f"health_cmd={args.health_cmd!r} output={health.get('stdout', '')[:300]}"
        else:
            failures.append("--server-snapshot is required (or pass --endpoint / --health-cmd)")

    repo_state = capture_repo_state(args.repo)
    if repo_state.get("error"):
        failures.append(f"--repo error: {repo_state['error']}")

    if failures:
        print("PREFLIGHT FAIL — benchmark launch blocked:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        if trunc_hits:
            print(f"  (truncation scan also found {len(trunc_hits)} hit(s):)", file=sys.stderr)
            for h in trunc_hits[:15]:
                print(f"    {h['file']}:{h['line']} [{','.join(h['kinds'])}] {h['text']}", file=sys.stderr)
        return 1

    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "checklist": "CHECKLIST.md",
        "created_at_utc": _utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "signed_by": args.signed_by.strip(),
        "repo": repo_state,
        "server_snapshot": server_snapshot,
        "endpoint_probe": ep_probe,
        "allow_busy": bool(args.allow_busy),
        "health_check": health,
        "runner_files": [str(Path(r).expanduser().resolve()) for r in args.runner],
        "truncation_scan_hits": trunc_hits,
        "truncation_audit": args.truncation_audit.strip(),
        "smoke_artifacts": [str(Path(s).expanduser().resolve()) for s in args.smoke_artifact],
        "grader_control": args.grader_control.strip(),
        "design": args.design.strip(),
        "reader_schedule": args.reader_schedule.strip(),
        "code_review": {
            "author": args.code_author.strip(),
            "reviewer": args.reviewer.strip(),
            "commit": full_sha,
            "record": args.review_record.strip(),
        },
        "stage_counts": stage_counts,
        "unchecked_imports": unchecked_imports,
        "runner_sha256": {str(f): _sha256(f) for f in reviewed_files},
    }

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(receipt, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)

    print(f"PREFLIGHT PASS: wrote signed receipt -> {out_path}")
    if unchecked_imports:
        print(f"  NOT compared with the reviewed commit (imported from elsewhere): {', '.join(unchecked_imports)}")
    print(
        f"  repo={repo_state.get('git_sha') or 'no-git'} dirty={repo_state.get('dirty_count')} "
        f"truncation_hits={len(trunc_hits)}"
    )
    if trunc_hits:
        for h in trunc_hits[:10]:
            print(f"  [scan] {h['file']}:{h['line']} [{','.join(h['kinds'])}] {h['text']}")
        if len(trunc_hits) > 10:
            print(f"  ... +{len(trunc_hits) - 10} more in receipt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
