# `local-home-clis`

Five standalone, pure Python 3.10+ standard-library CLIs (plus a tiny shared `cred_store.py` helper) for operating real smart-home and energy hardware directly — without third-party SDKs, abandoned vendor clouds, or heavyweight middleware.

See [WHITEPAPER.md](WHITEPAPER.md) for the architectural rationale, atomic rotating-token locking algorithm, SolarEdge credit budget model, eisy defense-in-depth off-limits guard, and protocol notes.

## Tools included

| Script | Device / API | Highlights |
|---|---|---|
| [`cred_store.py`](cred_store.py) | Shared helper | Env-var-first credential loading, `0600` JSON config files, `fsync` atomic writes, `fcntl.flock` double-checked locking for rotating OAuth2 tokens |
| [`ecobee.py`](ecobee.py) | ecobee thermostats | Keyless Auth0 Universal Login (OAuth2 + PKCE S256 + TOTP/SMS MFA) + refresh lifecycle, sensor & eCO2 reads, setpoint/climate holds, configurable off-limits write guard |
| [`solaredge.py`](solaredge.py) | SolarEdge Monitoring API V2 | OAuth2 rotating token lock, disk response cache (permanent cache for closed windows + overnight freeze), 2,000-credit/month local budget guard, automatic 30-day `DAY` chunking |
| [`ted5000.py`](ted5000.py) | TED Pro / TED 5000 gateways | Local HTTP XML + gzip `/history/export.xml` reader for orphaned gateways, dynamic channel discovery from `SystemSettings.xml`, strict `None`-vs-`0` measurement parsing |
| [`eisy.py`](eisy.py) | Universal Devices eisy / ISY (IoX) | Local HTTPS IoX REST API client (never SSH) with dynamic `pnode` expansion, scene/program inspection, and allowlist-only `raw` read guard for protected devices |
| [`kasa.py`](kasa.py) | TP-Link Kasa smart plugs | Local TCP:9999 autokey-XOR (`0xAB`) client for relay status/control and onboard firmware schedules (`list`/`add`/`del`/`clear`) |

## Run tests

All unit tests run completely offline with mocked HTTP/socket/temp files (zero LAN or internet traffic):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error -m unittest discover -s tests -v
```

## Configuration & credentials

Every CLI loads settings with strict precedence:

1. **CLI flags** (e.g. `--host`, `--site-id`, `--off-limits`)
2. **Environment variables**
3. **Optional `0600` JSON file** at `~/.config/local-home-clis/<tool>.json` (override with `--creds` / `--config` or `<TOOL>_CREDS` / `LOCAL_HOME_CLIS_CONFIG_DIR`)

Token caches and API usage counters live under `~/.cache/local-home-clis/` (override with `LOCAL_HOME_CLIS_CACHE_DIR`).

## Quick start

### 1. ecobee (`ecobee.py`)

```bash
export ECOBEE_USERNAME="you@example.com"
export ECOBEE_PASSWORD="your-password"
python3 ecobee.py login                  # add --mfa 123456 if MFA is enabled
python3 ecobee.py now                    # all thermostats, holds, eCO2, remote sensors
python3 ecobee.py set Hallway heat 70 --hours 3
python3 ecobee.py resume Hallway --all
```

Protect specific thermostats from write commands (`set`/`resume`) while keeping reads open:

```bash
export ECOBEE_OFF_LIMITS="Guest Cottage,500100200300"
```

### 2. SolarEdge V2 (`solaredge.py`)

```bash
export SOLAREDGE_CLIENT_ID="your-client-id"
export SOLAREDGE_CLIENT_SECRET="your-client-secret"
export SOLAREDGE_SITE_ID="9000001"
python3 solaredge.py login               # opens OAuth2 browser grant on localhost:8765
python3 solaredge.py status              # token health + monthly credit usage (0 credits)
python3 solaredge.py overview            # now / today / month / year / lifetime
python3 solaredge.py energy DAY --start 2026-06-01 --end 2026-07-15 --json
```

### 3. TED Pro / TED 5000 (`ted5000.py`)

```bash
export TED5000_HOST="192.0.2.10"
python3 ted5000.py all                   # live MTUs, dash totals, Spyder circuits, rate
python3 ted5000.py settings              # inspect discovered MTUs and Spyder channels
python3 ted5000.py history --kind mtu-daily --channel 1 --count 14
python3 ted5000.py day --date 2026-06-10 --json
```

### 4. Universal Devices eisy / ISY (`eisy.py`)

```bash
export EISY_HOST="192.0.2.20"
export EISY_USER="admin"
export EISY_PASS="your-password"
export EISY_OFF_LIMITS="ZW005_1"         # blocks writes to node, its pnode children,
                                         # containing scenes, referencing programs, and raw writes
python3 eisy.py nodes
python3 eisy.py dim "Desk Lamp" 50
python3 eisy.py raw nodes/ZW005_1/ST     # allowed (read-only allowlist)
python3 eisy.py raw nodes/ZW005_1/cmd/DOF  # REFUSED
```

### 5. TP-Link Kasa (`kasa.py`)

```bash
export KASA_HOSTS='{"patio":"plug1.lan","desk":"192.0.2.50"}'
python3 kasa.py status patio
python3 kasa.py on desk
python3 kasa.py schedule list patio
python3 kasa.py schedule add 07:30 on weekdays patio
python3 kasa.py schedule add 22:00 off daily patio
```

## License

MIT — see [LICENSE](../LICENSE).
