# Local-First, Zero-Dependency Smart-Home Device CLIs

## 1. Problem & Motivation

Smart-home and residential energy hardware regularly outlives the cloud services, developer programs, and SDK ecosystems built around it:

1. **Developer API shutdowns:** Vendors close self-service API key registration (e.g., ecobee ended new developer keys in March 2024) or retire simple API-key endpoints in favor of rate-limited OAuth2 flows with rotating single-use refresh tokens (SolarEdge Monitoring API V2).
2. **Orphaned hardware:** Energy monitors such as TED Pro / TED 5000 outlast their manufacturer's cloud servers by years while continuing to serve rich real-time and historical telemetry over local HTTP XML.
3. **Unintended actuation risk:** When AI agents or cron scripts gain CLI access to home controllers (Universal Devices eisy/ISY, ecobee thermostats), a single mistaken command—or a scene/program/raw-path side door—can power-cycle critical equipment (servers, freezers, pumps) or alter another household's thermostat.
4. **Dependency fragility:** Pulling heavyweight async frameworks and dozens of transitive packages to issue a few HTTP/TCP requests breaks across Python upgrades and slows agent tool execution.

`local-home-clis` addresses all four constraints with pure Python 3.10+ standard-library tools that run identically from an interactive shell, a cron job, or an AI agent tool call.

---

## 2. Shared Storage & Atomic Rotating-Token Lock (`cred_store.py`)

### Credential precedence & secret hygiene

Every tool reads credentials in strict priority order:

1. Explicit CLI arguments (where appropriate for non-secret hosts/IDs)
2. Process environment variables (`<TOOL>_*`)
3. Optional `0600` JSON file at `~/.config/local-home-clis/<tool>.json` (overridable via `--creds` / `--config`)

Placeholder values wrapped in `<...>` are ignored automatically so template configs never masquerade as real credentials. All writes create a unique temporary file in the target directory with `os.open(..., 0o600)` + `os.fchmod(fd, 0o600)` (immune to process `umask`), call `flush()` + `os.fsync()`, and atomically swap via `os.replace()`.

### Double-checked locking for rotating OAuth2 refresh tokens

Modern OAuth2 providers (including SolarEdge V2 and Auth0-backed flows) issue **single-use rotating refresh tokens**: redeeming `RT_0` returns `(AT_1, RT_1)` and immediately invalidates `RT_0`.

If two processes (e.g., an automated collector and an interactive CLI query) observe an expired access token during the same minute without synchronization:

1. Process A sends `RT_0`, receives `RT_1`, and writes it.
2. Process B sends `RT_0`, receives `400 invalid_grant`, and permanently breaks the grant (or triggers revocation of the entire token family).

`cred_store.rotate_token()` prevents this race using POSIX `fcntl.flock(LOCK_EX)` with double-checked locking:

```text
Fast path (unlocked):
  tok = read_json(token_path)
  if not force and is_fresh(tok):
      return tok

Slow path (under LOCK_EX on <token_path>.lock):
  latest = read_json(token_path)
  if is_fresh(latest) and (not force or latest.refresh_token != tok.refresh_token):
      return latest          # another caller rotated while we waited
  new_tok = refresh_fn(latest)
  write_json_atomic(token_path, new_tok, mode=0o600)   # fsync + replace BEFORE unlock
  return new_tok
```

Persisting `new_tok` atomically *before* releasing the lock guarantees that no caller ever observes an unlocked state where the server rotated the token without disk reflecting the new `refresh_token`.

---

## 3. Credit Budget Guard & Layered Caching (`solaredge.py`)

SolarEdge Monitoring API V2 enforces a hard Free-tier cap of **2,000 credits/month** (1 credit per API call, no paid overage on Free) plus a 10-call/minute burst limit. Unattended polling scripts will exhaust 2,000 credits in days without local discipline.

`solaredge.py` combines three layers:

1. **Three-tier disk response cache (`solaredge_v2_cache.json`):**
   - **Short TTL:** 14 minutes for `now`/`energy` (aligned to 15-minute telemetry buckets) and 25 minutes for full-day `power` series.
   - **Overnight solar freeze:** Between `20:30` and `05:30` local time, any entry cached after the most recent `20:30` boundary is reused without spending credits—production is zero in the dark.
   - **Permanent historical caching:** Any window whose end timestamp (`to_epoch`) closed at least 6 hours before the cache entry was fetched (`at >= to_epoch + 6h`) is treated as finalized and cached permanently (subject to 200-entry oldest-first eviction).
2. **Local monthly credit ceiling (`solaredge_v2_usage.json`):**
   - Incremented under a file lock per live HTTP request, keyed by `YYYY-MM` in site time.
   - Emits a warning to `stderr` at 80% (`1,600/2,000`).
   - Raises `CreditBudgetExceeded` *before* making an outbound HTTP call once `calls >= credit_limit`.
3. **Automatic `DAY` range chunking:**
   - Multi-month `energy DAY` queries are transparently split into 31-day spans (`timedelta(days=30)`) to satisfy V2 window limits while keeping cache keys stable per span.

---

## 4. Defense-in-Depth Off-Limits Guard (`eisy.py`)

On Universal Devices IoX controllers, **commands are HTTP GET requests** (`/rest/nodes/<addr>/cmd/DOF`). Protecting a critical load (such as a server rack, freezer, or medical device) solely inside `on`/`off`/`dim` leaves four bypass routes open:

| Bypass Route | Why naive node guards miss it | How `eisy.py` closes it |
|---|---|---|
| **Multi-endpoint devices** | Z-Wave devices expose multiple node addresses (`ZW005_1`, `ZW005_143`, ...) that change on re-inclusion | Queries `/rest/nodes` dynamically and expands every configured root via each node's `<pnode>` field (failing closed to roots on error) |
| **Scenes (`<group>`)** | Switching an "All Off" scene cuts power to every member without naming the protected node | Inspects `<group>/<members>/<link>` live from `/rest/nodes` and refuses any scene containing a protected node (fails closed if unreadable) |
| **Programs** | `program <id> runThen` invokes controller logic that can toggle any node | Fetches `/rest/programs/<id>?subfolders=true` and refuses `run`/`runThen`/`runElse` if any protected root appears in the program body (fails closed on error; `stop`/`enable`/`disable` allowed) |
| **`raw` REST paths** | A verb blocklist (`DON`, `DOF`) misses secondary mutating verbs (`RR`, `OL`, `BMAN`) and non-`/cmd/` paths (`/disable`, `/change`) | **Allowlist-only** guard: URL-decodes `%2F`, strips query strings, and permits *only* `nodes/<addr>/<PROP>` or `nodes/<addr>/cmd/<VERB>` where `<PROP>/<VERB> ∈ {QUERY, ST}` and query string is empty. Every other path is refused. |

**Explicitly named boundary:** Setting an IoX variable (`var <type> <id> <value>`) can indirectly trigger a controller program that watches that variable. Rather than falsely claiming static coverage or breaking unrelated variable automation, `eisy.py` emits a clear warning to `stderr` whenever a variable is written while off-limits rules are active.

---

## 5. Keyless Auth0 PKCE Flow & Honest Telemetry (`ecobee.py`)

1. **Auth0 Universal Login + PKCE (`S256`):** Generates a 64-byte URL-safe PKCE verifier, walks `auth.ecobee.com/authorize` → `/u/login/identifier` → `/u/login/password` → optional `/u/mfa-otp-challenge` or `/u/mfa-sms-challenge` using a single `http.cookiejar.CookieJar`, stops before following the external `authCallback` redirect to extract `?code=`, and exchanges it at `/oauth/token` with `offline_access`.
2. **Immediate durable persistence:** `ecobee.py login` atomically writes both the `0600` token cache and the `refresh_token` in the `0600` creds file so an interactive login can never print a token while leaving a stale token on disk.
3. **eCO2 labeling:** ecobee thermostats with indoor air-quality monitors report `actualCO2` as **eCO2** (derived from a VOC sensor rather than a dedicated NDIR CO2 sensor). `ecobee.py` labels it explicitly as an estimate (`eCO2 ~850 (est. moderate) [VOC-derived eCO2 estimate]`) so VOC spikes from cooking or cleaners are never misread as measured CO2 alarms.

---

## 6. Orphaned Local XML & Binary Framing Protocols (`ted5000.py`, `kasa.py`)

### TED Pro / TED 5000 (`ted5000.py`)

- **Dynamic channel discovery:** Reads MTU names and Spyder circuit group labels directly from `/api/SystemSettings.xml` (with optional JSON overrides), eliminating hardcoded panel wiring maps.
- **Measurement vs. structural parsing:** `_int_strict()` returns `None` on missing, empty, or non-numeric XML nodes so an unplugged or dead CT/MTU reports `null` / `-` rather than silently coercing to `0 W` / `0.0 V`.
- **Mandatory gzip handling on `/history/export.xml`:** The gateway compresses history exports regardless of `Accept-Encoding`; `decode_history_payload()` checks gzip magic bytes (`0x1f 0x8b`) directly. Historical `POWER` values are already in kWh (unlike `/api/` `TDY`/`MTD` values which are Wh), `TIME` epochs represent local period starts, and duplicate in-progress rows are deduplicated keeping the first occurrence.

### TP-Link Kasa (`kasa.py`)

- **Wire format (TCP port 9999):** 4-byte big-endian unsigned payload length followed by autokey-XOR obfuscated UTF-8 JSON with initial key `0xAB` (`171`):
  - Encrypt: `c_i = p_i ^ k_i`, `k_{i+1} = c_i`
  - Decrypt: `p_i = c_i ^ k_i`, `k_{i+1} = c_i`
- **Onboard firmware schedules:** Manages rules stored inside the plug's own flash (`schedule.{get_rules,add_rule,delete_rule,delete_all_rules}`), with `smin` in minutes past local midnight (`0..1439`), `sact` (`1`=ON, `0`=OFF), and 7-bit `wday` starting on Sunday. Schedules execute independently of any host computer.
