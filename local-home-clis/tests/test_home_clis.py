#!/usr/bin/env python3
"""Offline unit tests for local-home-clis.

All HTTP, HTTPS, and TCP calls are mocked in-process against synthetic payloads
and temporary directories — zero LAN or internet traffic.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import socket
import stat
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

# Ensure the package root is importable regardless of test runner cwd.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cred_store
import ecobee
import eisy
import kasa
import solaredge
import ted5000


class _FakeHTTPResponse:
    """Minimal context-manager response object compatible with urllib.request."""

    def __init__(self, body: bytes | str, status: int = 200, url: str = "http://mock/"):
        self._body = body.encode("utf-8") if isinstance(body, str) else body
        self.status = status
        self._url = url

    def read(self) -> bytes:
        return self._body

    def geturl(self) -> str:
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(code: int, body: str, headers: dict[str, str] | None = None):
    return urllib.error.HTTPError(
        url="https://mock.invalid/",
        code=code,
        msg="err",
        hdrs=headers or {},
        fp=io.BytesIO(body.encode("utf-8")),
    )


# ---------------------------------------------------------------------------
# 1. cred_store.py
# ---------------------------------------------------------------------------

class TestCredStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_env_precedence_and_file_loading(self):
        creds_file = self.dir / "demo.json"
        cred_store.write_json_atomic(
            creds_file,
            {
                "username": "file-user@example.com",
                "password": "file-password",
                "token": "<replace-me>",
            },
            mode=0o600,
        )
        env_map = {
            "username": "DEMO_USER",
            "password": "DEMO_PASS",
            "token": "DEMO_TOKEN",
        }
        with mock.patch.dict(os.environ, {"DEMO_USER": "env-user@example.com"}, clear=False):
            loaded = cred_store.load_creds("demo", env_map, creds_path=creds_file)

        self.assertEqual(loaded["username"], "env-user@example.com")
        self.assertEqual(loaded["password"], "file-password")
        self.assertNotIn("token", loaded)  # placeholder <...> ignored

    def test_atomic_write_sets_0600_mode(self):
        target = self.dir / "sub" / "secret.json"
        cred_store.write_json_atomic(target, {"api_token": "abc123"}, mode=0o600)
        mode = stat.S_IMODE(os.stat(target).st_mode)
        self.assertEqual(mode, 0o600)
        self.assertEqual(cred_store.read_json(target), {"api_token": "abc123"})

    def test_save_creds_merges_without_clobbering(self):
        target = self.dir / "tool.json"
        cred_store.save_creds("tool", {"a": "1", "b": "2"}, creds_path=target)
        cred_store.save_creds("tool", {"b": "updated", "c": "3"}, creds_path=target)
        self.assertEqual(
            cred_store.read_json(target), {"a": "1", "b": "updated", "c": "3"}
        )
        self.assertEqual(stat.S_IMODE(os.stat(target).st_mode), 0o600)

    def test_rotate_token_double_checked_locking_prevents_double_spend(self):
        token_path = self.dir / "tokens.json"
        cred_store.write_json_atomic(
            token_path,
            {"access_token": "stale", "refresh_token": "rt-0", "exp": 0},
            mode=0o600,
        )

        refresh_calls = []
        barrier = threading.Barrier(4)

        def is_fresh(tok):
            return bool(tok and tok.get("exp", 0) > time.time() + 60)

        def refresh_fn(latest):
            refresh_calls.append(latest["refresh_token"])
            time.sleep(0.05)
            return {
                "access_token": "fresh-at",
                "refresh_token": "rt-1",
                "exp": time.time() + 3600,
            }

        results = []

        def worker():
            barrier.wait()
            results.append(cred_store.rotate_token(token_path, is_fresh, refresh_fn))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(refresh_calls), 1)
        self.assertEqual(refresh_calls, ["rt-0"])
        self.assertTrue(all(r["access_token"] == "fresh-at" for r in results))
        self.assertEqual(cred_store.read_json(token_path)["refresh_token"], "rt-1")


# ---------------------------------------------------------------------------
# 2. ecobee.py
# ---------------------------------------------------------------------------

class TestEcobee(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cache = self.dir / "ecobee_tokens.json"
        self.creds_file = self.dir / "ecobee.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_token_refresh_and_cache_persistence(self):
        creds = {"refresh_token": "rt-initial"}
        fake_resp = {
            "access_token": "at-new-1",
            "refresh_token": "rt-rotated-1",
            "expires_in": 3600,
        }
        with mock.patch.object(ecobee, "_post_token", return_value=fake_resp) as m:
            tok1 = ecobee.access_token(
                creds, cache_path=self.cache, creds_path=self.creds_file
            )
            tok2 = ecobee.access_token(
                creds, cache_path=self.cache, creds_path=self.creds_file
            )

        self.assertEqual(tok1, "at-new-1")
        self.assertEqual(tok2, "at-new-1")
        self.assertEqual(m.call_count, 1)  # second call hit fresh cache
        self.assertEqual(stat.S_IMODE(os.stat(self.cache).st_mode), 0o600)
        self.assertEqual(
            cred_store.read_json(self.creds_file)["refresh_token"], "rt-rotated-1"
        )

    def test_fetch_thermostats_retries_once_on_expired_code_14(self):
        creds = {"refresh_token": "rt-1"}
        cred_store.write_json_atomic(
            self.cache,
            {"access_token": "expired-at", "refresh_token": "rt-1", "exp": time.time() + 1800},
        )
        calls = {"get": 0}

        def fake_get(token):
            calls["get"] += 1
            if calls["get"] == 1:
                raise _http_error(500, json.dumps({"status": {"code": 14, "message": "expired"}}))
            return [{"identifier": "1001", "name": "Main Floor"}]

        with (
            mock.patch.object(ecobee, "_get_thermostats", side_effect=fake_get),
            mock.patch.object(
                ecobee,
                "_post_token",
                return_value={"access_token": "fresh-at", "refresh_token": "rt-2", "expires_in": 3600},
            ),
        ):
            out = ecobee.fetch_thermostats(creds, cache_path=self.cache)

        self.assertEqual(calls["get"], 2)
        self.assertEqual(out[0]["name"], "Main Floor")

    def test_thermostat_status_sensor_and_eco2_parsing(self):
        raw = {
            "identifier": "500100200300",
            "name": "Hallway",
            "modelNumber": "apolloSmart",
            "equipmentStatus": "compCool1,fan",
            "settings": {"hvacMode": "auto"},
            "runtime": {
                "connected": True,
                "actualTemperature": 715,
                "actualHumidity": 46,
                "desiredHeat": 680,
                "desiredCool": 730,
                "desiredFanMode": "auto",
                "actualCO2": 850,
                "actualVOC": 320,
                "actualAQScore": 78,
                "actualAQAccuracy": 3,
            },
            "weather": {
                "forecasts": [
                    {
                        "temperature": 812,
                        "condition": "Partly Cloudy",
                        "relativeHumidity": 55,
                        "dewpoint": 610,
                        "tempHigh": 845,
                        "tempLow": 625,
                    }
                ]
            },
            "events": [
                {
                    "running": True,
                    "type": "hold",
                    "heatHoldTemp": 690,
                    "coolHoldTemp": 725,
                    "holdClimateRef": "home",
                    "endDate": "2026-07-01",
                    "endTime": "22:00:00",
                }
            ],
            "remoteSensors": [
                {
                    "name": "Office",
                    "type": "ecobee3_remote_sensor",
                    "capability": [
                        {"type": "temperature", "value": "704"},
                        {"type": "occupancy", "value": "true"},
                    ],
                },
                {
                    "name": "Guest Room",
                    "type": "ecobee3_remote_sensor",
                    "capability": [
                        {"type": "temperature", "value": "unknown"},
                        {"type": "occupancy", "value": "false"},
                    ],
                },
            ],
        }
        parsed = ecobee.parse_thermostat(raw)
        self.assertEqual(parsed["temp_f"], 71.5)
        self.assertEqual(parsed["heat_sp_f"], 68.0)
        self.assertEqual(parsed["cool_sp_f"], 73.0)
        self.assertEqual(parsed["air"]["co2_ppm"], 850)
        self.assertEqual(ecobee.eco2_label(850), "est. moderate")
        self.assertEqual(parsed["hold"]["cool_f"], 72.5)
        self.assertEqual(parsed["sensors"][0]["temp_f"], 70.4)
        self.assertEqual(parsed["sensors"][0]["occupancy"], "occupied")
        self.assertIsNone(parsed["sensors"][1]["temp_f"])
        self.assertEqual(parsed["sensors"][1]["occupancy"], "empty")
        extra = ecobee.render_extra(parsed)
        self.assertIn("eCO2 ~850", extra)
        self.assertIn("Office 70.4°F [occupied]", extra)

    def test_hold_and_mode_payload_construction(self):
        thermo = {
            "id": "500100200300",
            "name": "Hallway",
            "heat_sp_f": 68.0,
            "cool_sp_f": 73.0,
        }
        body_mode, _ = ecobee.build_set_payload(thermo, "mode", ["COOL"])
        self.assertEqual(
            body_mode,
            {
                "selection": {"selectionType": "thermostats", "selectionMatch": "500100200300"},
                "thermostat": {"settings": {"hvacMode": "cool"}},
            },
        )

        body_heat, _ = ecobee.build_set_payload(
            thermo, "heat", ["70.5"], hold_type="nextTransition", hold_hours=4
        )
        fn = body_heat["functions"][0]
        self.assertEqual(fn["type"], "setHold")
        self.assertEqual(fn["params"]["holdType"], "holdHours")
        self.assertEqual(fn["params"]["holdHours"], "4")
        self.assertEqual(fn["params"]["heatHoldTemp"], 705)
        self.assertEqual(fn["params"]["coolHoldTemp"], 730)

        body_clim, _ = ecobee.build_set_payload(
            thermo, "climate", ["sleep"], hold_type="indefinite"
        )
        self.assertEqual(
            body_clim["functions"][0]["params"],
            {"holdType": "indefinite", "holdClimateRef": "sleep"},
        )

        body_res = ecobee.build_resume_payload(thermo, resume_all=True)
        self.assertEqual(
            body_res["functions"][0],
            {"type": "resumeProgram", "params": {"resumeAll": True}},
        )

    def test_off_limits_blocks_writes_only(self):
        sample = [
            {
                "identifier": "999000111222",
                "name": "Guest Cottage",
                "runtime": {"actualTemperature": 700, "desiredHeat": 680, "desiredCool": 740},
                "settings": {"hvacMode": "auto"},
            }
        ]
        with mock.patch.object(ecobee, "fetch_thermostats", return_value=sample):
            # Allowed when not in off-limits set
            t = ecobee.resolve({}, "Guest Cottage", off_limits=set())
            self.assertEqual(t["id"], "999000111222")
            # Blocked by ID
            with self.assertRaises(SystemExit) as ctx:
                ecobee.resolve({}, "Guest Cottage", off_limits={"999000111222"})
            self.assertIn("REFUSED", str(ctx.exception))
            # Blocked by name
            with self.assertRaises(SystemExit) as ctx2:
                ecobee.resolve({}, "999000111222", off_limits={"guest cottage"})
            self.assertIn("REFUSED", str(ctx2.exception))


# ---------------------------------------------------------------------------
# 3. solaredge.py
# ---------------------------------------------------------------------------

class TestSolarEdge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.tpath = self.dir / "tokens.json"
        self.cpath = self.dir / "cache.json"
        self.upath = self.dir / "usage.json"
        self.creds_path = self.dir / "solaredge.json"
        cred_store.write_json_atomic(
            self.creds_path,
            {
                "client_id": "cid-demo",
                "client_secret": "csec-demo",
                "site_id": "9000001",
                "tz": "UTC",
            },
        )
        cred_store.write_json_atomic(
            self.tpath,
            {
                "access_token": "valid-at",
                "refresh_token": "rt-0",
                "expires_in": 7200,
                "obtained_at": int(time.time()),
                "site_id": "9000001",
            },
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_cache_hit_vs_miss_and_finalized_window(self):
        calls = {"http": 0}

        def fake_urlopen(req, timeout=20):
            calls["http"] += 1
            return _FakeHTTPResponse(json.dumps({"values": [{"timestamp": "2026-06-01T12:00:00Z", "value": 4200}]}))

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            r1 = solaredge.get(
                "/sites/9000001/power",
                tpath=self.tpath,
                cpath=self.cpath,
                upath=self.upath,
                tz=timezone.utc,
                resolution="QUARTER_HOUR",
            )
            # Second call within max_age hits cache (no HTTP call, no extra credit)
            r2 = solaredge.get(
                "/sites/9000001/power",
                tpath=self.tpath,
                cpath=self.cpath,
                upath=self.upath,
                tz=timezone.utc,
                resolution="QUARTER_HOUR",
            )
            # --fresh bypasses cache
            r3 = solaredge.get(
                "/sites/9000001/power",
                fresh=True,
                tpath=self.tpath,
                cpath=self.cpath,
                upath=self.upath,
                tz=timezone.utc,
                resolution="QUARTER_HOUR",
            )

        self.assertEqual(r1, r2)
        self.assertEqual(r1, r3)
        self.assertEqual(calls["http"], 2)
        _, used = solaredge.read_usage(upath=self.upath, tz=timezone.utc)
        self.assertEqual(used, 2)

        # Finalized historical window (fetched >= 6h after window close) stays cached forever
        old_close = 1_700_000_000.0
        solaredge._cache_store(
            "hist-key",
            {"ok": True},
            cpath=self.cpath,
            now_ts=old_close + solaredge.FINAL_AFTER_S + 10,
        )
        hit = solaredge._cache_lookup(
            "hist-key",
            max_age_s=60,
            to_epoch=old_close,
            cpath=self.cpath,
            tz=timezone.utc,
            now_ts=old_close + 30 * 86400,
        )
        self.assertEqual(hit, {"ok": True})

    def test_credit_budget_enforcement(self):
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        cred_store.write_json_atomic(self.upath, {"month": month, "calls": 2000})

        with mock.patch("urllib.request.urlopen") as m_open:
            with self.assertRaises(solaredge.CreditBudgetExceeded):
                solaredge.get(
                    "/sites/9000001/power",
                    tpath=self.tpath,
                    cpath=self.cpath,
                    upath=self.upath,
                    tz=timezone.utc,
                    credit_limit=2000,
                )
            self.assertEqual(m_open.call_count, 0)

    def test_date_chunking(self):
        day_spans = solaredge.date_chunks(date(2026, 1, 1), date(2026, 3, 15), "DAY")
        self.assertEqual(
            day_spans,
            [
                (date(2026, 1, 1), date(2026, 1, 31)),
                (date(2026, 2, 1), date(2026, 3, 3)),
                (date(2026, 3, 4), date(2026, 3, 15)),
            ],
        )
        month_spans = solaredge.date_chunks(date(2026, 1, 1), date(2026, 12, 31), "MONTH")
        self.assertEqual(month_spans, [(date(2026, 1, 1), date(2026, 12, 31))])

    def test_rotating_token_lock_refreshes_once_atomically(self):
        cred_store.write_json_atomic(
            self.tpath,
            {
                "access_token": "expired-at",
                "refresh_token": "rt-old",
                "expires_in": 7200,
                "obtained_at": 1000,
                "site_id": "9000001",
            },
        )
        seen_rts = []
        barrier = threading.Barrier(3)

        def fake_token_req(body, timeout):
            seen_rts.append(body["refresh_token"])
            time.sleep(0.05)
            return {
                "access_token": "at-rotated",
                "refresh_token": "rt-new",
                "expires_in": 7200,
            }

        results = []

        def worker():
            barrier.wait()
            results.append(
                solaredge.access_token(creds_path=self.creds_path, tpath=self.tpath)
            )

        with mock.patch.object(solaredge, "_token_request", side_effect=fake_token_req):
            threads = [threading.Thread(target=worker) for _ in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        self.assertEqual(seen_rts, ["rt-old"])
        self.assertEqual(results, ["at-rotated", "at-rotated", "at-rotated"])
        saved = cred_store.read_json(self.tpath)
        self.assertEqual(saved["refresh_token"], "rt-new")
        self.assertEqual(stat.S_IMODE(os.stat(self.tpath).st_mode), 0o600)


# ---------------------------------------------------------------------------
# 4. ted5000.py
# ---------------------------------------------------------------------------

class TestTed5000(unittest.TestCase):
    SETTINGS_XML = """
    <SystemSettings>
      <NumberMTU>2</NumberMTU>
      <MTUs>
        <MTU><MTUNumber>1</MTUNumber><MTUDescription>MainPanel</MTUDescription></MTU>
        <MTU><MTUNumber>2</MTUNumber><MTUDescription>SolarArray</MTUDescription></MTU>
      </MTUs>
      <MTUType1>0</MTUType1>
      <MTUType2>1</MTUType2>
      <Spyders>
        <Spyder>
          <Group><Description>HVAC</Description></Group>
          <Group><Description>Dryer</Description></Group>
          <Group><Description></Description></Group>
          <Group><Description>Charger</Description></Group>
        </Spyder>
      </Spyders>
      <Gateway>
        <GatewayID>AABBCC</GatewayID>
        <GatewayDescription>EnergyGateway</GatewayDescription>
      </Gateway>
    </SystemSettings>
    """

    OVERVIEW_XML = """
    <SystemOverview>
      <MTUVal>
        <MTU1><Value>2450</Value><KVA>2510</KVA><PF>976</PF><Voltage>1214</Voltage></MTU1>
        <MTU2><Value></Value><KVA></KVA><PF></PF><Voltage></Voltage></MTU2>
      </MTUVal>
    </SystemOverview>
    """

    DASH_XML = """
    <DashData>
      <Now>2450</Now>
      <TDY>18450</TDY>
      <MTD>412300</MTD>
      <Avg>21500</Avg>
      <Proj>645000</Proj>
      <Voltage>1214</Voltage>
    </DashData>
    """

    SPYDER_XML = """
    <SpyderData>
      <Spyder>
        <Group><Now>1800</Now><TDY>6250</TDY><MTD>140500</MTD></Group>
        <Group><Now>0</Now><TDY>1500</TDY><MTD>12000</MTD></Group>
        <Group><Now>0</Now><TDY>0</TDY><MTD>0</MTD></Group>
        <Group><Now>0</Now><TDY>0</TDY><MTD>45000</MTD></Group>
      </Spyder>
    </SpyderData>
    """

    RATE_XML = """
    <Rate>
      <Time>1750000000</Time>
      <Value>16543</Value>
      <Tier>1</Tier>
      <TOU>0</TOU>
      <MeterReadDate>15</MeterReadDate>
      <DaysLeft>12</DaysLeft>
    </Rate>
    """

    def test_xml_parsing_and_scaling(self):
        settings = ted5000.parse_settings_xml(ET.fromstring(self.SETTINGS_XML))
        mtu_ch, spy_ch = ted5000.discover_channels(settings)
        self.assertEqual(mtu_ch, {1: "MainPanel", 2: "SolarArray"})
        self.assertEqual(spy_ch, {1: "HVAC", 2: "Dryer", 4: "Charger"})

        live = ted5000.parse_live_xml(ET.fromstring(self.OVERVIEW_XML), settings)
        self.assertEqual(live[0]["power_w"], 2450)
        self.assertAlmostEqual(live[0]["voltage_v"], 121.4)
        self.assertAlmostEqual(live[0]["pf"], 0.976)
        # Missing/blank readings preserve None instead of coercing to 0
        self.assertIsNone(live[1]["power_w"])
        self.assertIsNone(live[1]["voltage_v"])
        rendered_live = ted5000.render_live(live)
        self.assertIn("-", rendered_live)

        dash = ted5000.parse_dash_xml(ET.fromstring(self.DASH_XML))
        self.assertAlmostEqual(dash["today_kwh"], 18.45)
        self.assertAlmostEqual(dash["mtd_kwh"], 412.3)
        self.assertAlmostEqual(dash["voltage_v"], 121.4)

        circuits = ted5000.parse_circuits_xml(ET.fromstring(self.SPYDER_XML), settings)
        # Unnamed all-zero channel 3 skipped; named zero-now channel 4 kept
        self.assertEqual([c["name"] for c in circuits], ["HVAC", "Dryer", "Charger"])
        self.assertAlmostEqual(circuits[0]["today_kwh"], 6.25)
        self.assertAlmostEqual(circuits[2]["mtd_kwh"], 45.0)

        rate = ted5000.parse_rate_xml(ET.fromstring(self.RATE_XML))
        self.assertAlmostEqual(rate["rate_per_kwh"], 0.16543)
        self.assertEqual(rate["days_left_in_cycle"], 12)

    def test_gzip_history_export_decoding_and_dedup(self):
        ts1 = int(datetime(2026, 6, 10, 0, 0).timestamp())
        ts2 = int(datetime(2026, 6, 11, 0, 0).timestamp())
        xml_doc = f"""
        <History>
          <Row><TIME>{ts1}</TIME><POWER>31.250</POWER><COST>5.12</COST></Row>
          <Row><TIME>{ts1}</TIME><POWER>99.999</POWER><COST>9.99</COST></Row>
          <Row><TIME>{ts2}</TIME><POWER>28.400</POWER><COST>4.65</COST></Row>
        </History>
        """.encode("utf-8")
        gz_bytes = gzip.compress(xml_doc)

        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(gz_bytes)):
            rows = ted5000.parse_history("192.0.2.10", "mtu-daily", 1, 5, 5.0)

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["date"], "2026-06-10")
        self.assertAlmostEqual(rows[0]["kwh"], 31.25)  # already kWh; NOT divided by 1000
        self.assertEqual(rows[1]["date"], "2026-06-11")
        self.assertAlmostEqual(rows[1]["kwh"], 28.4)

    def test_dynamic_day_totals_distinguishes_missing(self):
        ts = int(datetime(2026, 6, 10, 0, 0).timestamp())
        history_with_row = f"<H><R><TIME>{ts}</TIME><POWER>0.000</POWER></R></H>"
        history_empty = "<H></H>"

        def fake_parse_history(host, kind, ch, count, timeout):
            if kind == "mtu-daily" and ch == 1:
                return ted5000.parse_history_xml(history_with_row)
            return ted5000.parse_history_xml(history_empty)

        with mock.patch.object(ted5000, "parse_history", side_effect=fake_parse_history):
            totals, missing = ted5000.day_totals(
                "192.0.2.10",
                "2026-06-10",
                5.0,
                mtu_channels={1: "MainPanel", 2: "SolarArray"},
                spyder_channels={1: "HVAC"},
            )

        self.assertEqual(totals, {"MainPanel": 0.0})
        self.assertEqual(missing, ["SolarArray", "HVAC"])


# ---------------------------------------------------------------------------
# 5. eisy.py
# ---------------------------------------------------------------------------

class TestEisy(unittest.TestCase):
    NODES_XML = b"""
    <nodes>
      <node flag="128">
        <address>ZW005_1</address>
        <pnode>ZW005_1</pnode>
        <name>Server Rack Relay</name>
        <type>4.16.1.0</type>
        <enabled>true</enabled>
        <family>4</family>
      </node>
      <node flag="0">
        <address>ZW005_143</address>
        <pnode>ZW005_1</pnode>
        <name>Server Rack Energy</name>
        <type>4.16.1.0</type>
        <enabled>true</enabled>
        <family>4</family>
      </node>
      <node flag="128">
        <address>1A 2B 3C 1</address>
        <pnode>1A 2B 3C 1</pnode>
        <name>Desk Lamp</name>
        <type>1.14.65.0</type>
        <enabled>true</enabled>
        <family>1</family>
      </node>
      <group flag="132">
        <address>10001</address>
        <name>All Off Scene</name>
        <members>
          <link type="16">1A 2B 3C 1</link>
          <link type="16">ZW005_143</link>
        </members>
      </group>
      <group flag="132">
        <address>10002</address>
        <name>Living Lights</name>
        <members>
          <link type="16">1A 2B 3C 1</link>
        </members>
      </group>
    </nodes>
    """

    STATUS_XML = b"""
    <status>
      <node id="ZW005_1">
        <property id="ST" value="100" formatted="On" uom="78"/>
      </node>
      <node id="1A 2B 3C 1">
        <property id="ST" value="128" formatted="50%" uom="51"/>
      </node>
    </status>
    """

    def test_nodes_and_status_xml_parsing(self):
        nodes, groups = eisy.parse_nodes_xml(self.NODES_XML)
        self.assertEqual(len(nodes), 3)
        self.assertEqual(nodes[2]["address"], "1A 2B 3C 1")
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["members"], 2)

        st = eisy.parse_status_xml(self.STATUS_XML)
        self.assertEqual(eisy._state_str(st["ZW005_1"]), "On")
        self.assertEqual(eisy._state_str(st["1A 2B 3C 1"]), "50%")

    def test_off_limits_env_and_pnode_guard(self):
        creds = {"host": "192.0.2.20", "port": "8443", "username": "u", "password": "p"}
        with mock.patch.dict(os.environ, {"EISY_OFF_LIMITS": "ZW005_1"}, clear=False):
            roots, names = eisy.load_off_limits()
        self.assertEqual(roots, {"ZW005_1"})

        with mock.patch.object(eisy, "rest", return_value=self.NODES_XML):
            # Child node ZW005_143 expanded via pnode=ZW005_1 is blocked
            with self.assertRaises(SystemExit) as ctx_child:
                eisy.guard(
                    "node",
                    {"address": "ZW005_143", "name": "Server Rack Energy"},
                    creds=creds,
                    off_limits_roots=roots,
                    off_limits_names=names,
                )
            self.assertIn("REFUSED", str(ctx_child.exception))

            # Scene containing protected child is blocked
            with self.assertRaises(SystemExit) as ctx_scene:
                eisy.guard(
                    "scene",
                    {"address": "10001", "name": "All Off Scene"},
                    creds=creds,
                    off_limits_roots=roots,
                    off_limits_names=names,
                )
            self.assertIn("REFUSED", str(ctx_scene.exception))

            # Unrelated node and scene pass
            eisy.guard(
                "node",
                {"address": "1A 2B 3C 1", "name": "Desk Lamp"},
                creds=creds,
                off_limits_roots=roots,
                off_limits_names=names,
            )
            eisy.guard(
                "scene",
                {"address": "10002", "name": "Living Lights"},
                creds=creds,
                off_limits_roots=roots,
                off_limits_names=names,
            )

    def test_raw_path_allowlist_allows_reads_and_blocks_mutations(self):
        creds = {"host": "192.0.2.20", "port": "8443", "username": "u", "password": "p"}
        roots = {"ZW005_1"}

        with mock.patch.object(eisy, "rest", return_value=self.NODES_XML):
            # Allowed read-only shapes
            eisy.guard_raw_path("nodes/ZW005_1/ST", creds=creds, off_limits_roots=roots)
            eisy.guard_raw_path("nodes/ZW005_1/cmd/QUERY", creds=creds, off_limits_roots=roots)
            eisy.guard_raw_path("/rest/nodes/ZW005_143/cmd/ST", creds=creds, off_limits_roots=roots)
            # Non-protected node mutations remain allowed
            eisy.guard_raw_path("nodes/1A%202B%203C%201/cmd/DOF", creds=creds, off_limits_roots=roots)

            # Mutating verbs, non-cmd endpoints, %2F bypasses, query tails, and scenes blocked
            blocked_paths = [
                "nodes/ZW005_1/cmd/DOF",
                "nodes/ZW005_1/cmd/DON",
                "nodes/ZW005_1/cmd/RR",
                "nodes/ZW005_1/disable",
                "nodes/ZW005_143/cmd/DOF",
                "nodes%2FZW005_1%2Fcmd%2FDOF",
                "nodes/ZW005_1/ST?force=1",
                "nodes/10001/cmd/DOF",
            ]
            for bad in blocked_paths:
                with self.subTest(path=bad):
                    with self.assertRaises(SystemExit) as ctx:
                        eisy.guard_raw_path(bad, creds=creds, off_limits_roots=roots)
                    self.assertIn("REFUSED", str(ctx.exception))

    def test_program_guard_blocks_run_and_allows_stop(self):
        creds = {"host": "192.0.2.20", "port": "8443", "username": "u", "password": "p"}
        roots = {"ZW005_1"}

        def fake_rest(_creds, path):
            if path == "nodes":
                return self.NODES_XML
            if path.startswith("programs/000A"):
                return b"<program id='000A'><then><cmd id='DOF' node='ZW005_1'/></then></program>"
            return b"<RestResponse succeeded='true'/>"

        with mock.patch.object(eisy, "rest", side_effect=fake_rest):
            with self.assertRaises(SystemExit) as ctx:
                eisy.cmd_program(creds, "000A", "runThen", off_limits_roots=roots)
            self.assertIn("REFUSED", str(ctx.exception))
            # stop is permitted
            with mock.patch("sys.stdout", new_callable=io.StringIO):
                eisy.cmd_program(creds, "000A", "stop", off_limits_roots=roots)


# ---------------------------------------------------------------------------
# 6. kasa.py
# ---------------------------------------------------------------------------

class TestKasa(unittest.TestCase):
    def test_autokey_xor_encrypt_decrypt_roundtrip(self):
        payload = {"system": {"set_relay_state": {"state": 1}}}
        raw = json.dumps(payload, separators=(",", ":"))
        enc = kasa.encrypt(raw)
        self.assertNotEqual(enc, raw.encode("utf-8"))
        # First byte is 0xAB ^ ord('{') = 171 ^ 123 = 208
        self.assertEqual(enc[0], 171 ^ ord("{"))
        self.assertEqual(kasa.decrypt(enc), raw)

        pkt = kasa.encode_packet(payload)
        self.assertEqual(kasa.decode_packet(pkt), payload)

        with self.assertRaises(ValueError):
            kasa.decode_packet(pkt[:6])

    def test_schedule_encoding_and_decoding(self):
        self.assertEqual(kasa.parse_days(""), [1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(kasa.parse_days("weekdays"), [0, 1, 1, 1, 1, 1, 0])
        self.assertEqual(kasa.parse_days("weekends"), [1, 0, 0, 0, 0, 0, 1])
        self.assertEqual(kasa.parse_days("mon,wed,fri"), [0, 1, 0, 1, 0, 1, 0])

        self.assertEqual(kasa.format_days([1] * 7), "every day")
        self.assertEqual(kasa.format_days([0, 1, 1, 1, 1, 1, 0]), "weekdays")
        self.assertEqual(kasa.format_days([0, 1, 0, 1, 0, 1, 0]), "mon,wed,fri")

        self.assertEqual(kasa.parse_hhmm("07:45"), 465)
        self.assertEqual(kasa.format_time(465), "07:45")

        rule = kasa.build_schedule_rule("18:30", "off", "mon,thu")
        self.assertEqual(rule["smin"], 18 * 60 + 30)
        self.assertEqual(rule["sact"], 0)
        self.assertEqual(rule["wday"], [0, 1, 0, 0, 1, 0, 0])
        self.assertEqual(rule["stime_opt"], 0)
        self.assertEqual(rule["eact"], -1)

    def test_host_resolution_from_env_and_socket_send(self):
        with mock.patch.dict(
            os.environ,
            {"KASA_HOSTS": '{"patio":"plug1.lan","desk":"192.0.2.50"}', "KASA_DEFAULT_HOST": "patio"},
            clear=False,
        ):
            hosts, default = kasa.load_host_config()
        self.assertEqual(kasa.host_for(None, hosts, default), "plug1.lan")
        self.assertEqual(kasa.host_for("desk", hosts, default), "192.0.2.50")
        self.assertEqual(kasa.host_for("198.51.100.9", hosts, default), "198.51.100.9")

        with self.assertRaises(SystemExit):
            kasa.host_for(None, {}, None)

        # Mock TCP socket round-trip
        reply_pkt = kasa.encode_packet(
            {"system": {"get_sysinfo": {"alias": "Patio", "model": "KP401", "relay_state": 1}}}
        )
        sent_chunks = []

        class _FakeSocket:
            def __init__(self, *args, **kwargs):
                self._buf = io.BytesIO(reply_pkt)

            def settimeout(self, t):
                pass

            def connect(self, addr):
                self.addr = addr

            def sendall(self, data):
                sent_chunks.append(data)

            def recv(self, n):
                return self._buf.read(n)

            def close(self):
                pass

        with mock.patch.object(socket, "socket", _FakeSocket):
            info = kasa.get_sysinfo("192.0.2.50")

        self.assertEqual(info["alias"], "Patio")
        self.assertEqual(info["relay_state"], 1)
        self.assertEqual(
            kasa.decode_packet(sent_chunks[0]), {"system": {"get_sysinfo": {}}}
        )


if __name__ == "__main__":
    unittest.main()
