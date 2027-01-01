#!/usr/bin/env python3
"""Offline unit & integration test suite for llm-switchboard.

Exercises all six core engineering features, configuration loading, bearer auth,
key rotation, error taxonomy, and optional egress redaction using local loopback
mock HTTP servers (zero external network calls).

Run:
    PYTHONDONTWRITEBYTECODE=1 python3 -W error -m unittest discover -s tests -v
"""
from __future__ import annotations

import http.client
import http.server
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import switchboard as sb_mod  # noqa: E402


# ── Loopback Mock HTTP Server Helper ──────────────────────────────────────────


class _MockServer:
    """Reusable loopback HTTP mock server with clean shutdown."""

    def __init__(self, routes: dict[tuple[str, str], Any]) -> None:
        self.routes = routes
        self.requests: list[dict[str, Any]] = []
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _handle(self, method: str) -> None:
                path = self.path.split("?", 1)[0]
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = raw.decode("utf-8", "replace")
                rec = {
                    "method": method,
                    "path": path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
                parent.requests.append(rec)

                handler = parent.routes.get((method, path))
                if handler is None:
                    self._send_json(404, {"error": f"mock route not found: {method} {path}"})
                    return
                if callable(handler):
                    handler(self, rec)
                    return
                code, payload = handler
                self._send_json(code, payload)

            def _send_json(self, code: int, obj: Any) -> None:
                data = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


def _http_request(
    port: int,
    method: str,
    path: str,
    *,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        req_headers = dict(headers or {})
        payload = None
        if body is not None:
            payload = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, data
    finally:
        conn.close()


def _sse_event(content: str | None = None, role: str | None = None) -> list[bytes]:
    delta = {k: v for k, v in (("role", role), ("content", content)) if v is not None}
    return [
        b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}).encode("utf-8") + b"\n",
        b"\n",
    ]


def _extract_sse_text(chunks: list[bytes]) -> str:
    parts: list[str] = []
    for raw in chunks:
        for line in raw.decode("utf-8", "replace").splitlines():
            s = line.strip()
            if s.startswith("data:") and "[DONE]" not in s:
                obj = json.loads(s[5:])
                parts.append(obj["choices"][0]["delta"].get("content") or "")
    return "".join(parts)


# ── Pure Unit Tests ───────────────────────────────────────────────────────────


class TestEmptyThinkFilter(unittest.TestCase):
    def test_strip_empty_think_plain(self) -> None:
        self.assertEqual(sb_mod.strip_empty_think("<think>\n\n</think>\n\nHello"), "Hello")
        self.assertEqual(sb_mod.strip_empty_think("   <think>   </think>  Hi"), "Hi")
        self.assertEqual(sb_mod.strip_empty_think("Hello <think></think> there"), "Hello <think></think> there")
        self.assertEqual(sb_mod.strip_empty_think("<think>plan</think>Hi"), "<think>plan</think>Hi")
        self.assertEqual(sb_mod.strip_empty_think("<think>\n\n"), "<think>\n\n")
        self.assertEqual(sb_mod.strip_empty_think(123), 123)

    def test_stream_filter_behaviors(self) -> None:
        def run(chunks: list[bytes]) -> list[bytes]:
            out: list[bytes] = []
            filt = sb_mod.ThinkStreamFilter(out.append)
            for chunk in chunks:
                filt.feed(chunk)
            filt.close()
            return out

        done = [b"data: [DONE]\n", b"\n"]
        tagged = (
            _sse_event(role="assistant", content="")
            + _sse_event("<think>")
            + _sse_event("\n\n")
            + _sse_event("</think>")
            + _sse_event("\n\n")
            + _sse_event("Hel")
            + _sse_event("lo")
            + done
        )
        out = run(tagged)
        self.assertEqual(_extract_sse_text(out), "Hello")
        self.assertTrue(any(b"[DONE]" in chunk for chunk in out))

        plain = _sse_event(role="assistant", content="") + _sse_event("Hi") + _sse_event(" there") + done
        self.assertEqual(run(plain), plain)

        heart = _sse_event("<") + _sse_event("3 you") + done
        self.assertEqual(run(heart), heart)
        self.assertEqual(_extract_sse_text(run(heart)), "<3 you")

        real_think = _sse_event("<think>") + _sse_event("plan") + _sse_event("</think>") + _sse_event("Hi") + done
        self.assertEqual(run(real_think), real_think)

        unterminated = _sse_event("<think>") + _sse_event("\n") + done
        self.assertEqual(run(unterminated), unterminated)


class TestToolDialectConversion(unittest.TestCase):
    def test_tool_msgs_to_native_preserves_plain_messages(self) -> None:
        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        self.assertEqual(sb_mod.tool_msgs_to_native(msgs), msgs)

    def test_tool_msgs_roundtrip(self) -> None:
        msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"city": "Boston"}'},
                    }
                ],
            }
        ]
        native = sb_mod.tool_msgs_to_native(msgs)
        self.assertEqual(native[0]["tool_calls"][0]["function"]["arguments"], {"city": "Boston"})

        back = sb_mod.tool_calls_to_openai(native[0]["tool_calls"])
        self.assertEqual(back[0]["id"], "call_0")
        self.assertEqual(back[0]["type"], "function")
        self.assertEqual(json.loads(back[0]["function"]["arguments"]), {"city": "Boston"})


class TestConfigAndKeyStore(unittest.TestCase):
    def test_default_config_is_loopback_and_claim_disabled(self) -> None:
        cfg = sb_mod.load_config(environ={})
        self.assertEqual(cfg.host, "127.0.0.1")
        self.assertEqual(cfg.port, 8330)
        self.assertEqual(cfg.starve_floor, 6000)
        self.assertIsNone(cfg.local_gpu_claim_file)
        self.assertIsNone(cfg.api_key)
        self.assertIn("openai/gpt-4o", cfg.cloud_models)
        self.assertIn("gemini/gemini-2.5-pro", cfg.cloud_models)

    def test_external_json_config_and_env_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "switchboard.json")
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "host": "127.0.0.1",
                        "port": 9100,
                        "starve_floor": 4500,
                        "measured_context": {"custom:7b": 131072},
                        "providers": {
                            "acme": {"base_url": "https://api.acme.test", "api_key_env": "ACME_KEY"}
                        },
                        "cloud_models": {
                            "acme/model-1": {
                                "provider": "acme",
                                "upstream": "m1",
                                "starves": True,
                                "vision": False,
                                "tools": True,
                                "context_length": 64000,
                                "context_length_source": "published (acme)",
                            }
                        },
                    },
                    fh,
                )

            cfg = sb_mod.load_config(
                config_path=cfg_path,
                environ={"SWITCHBOARD_PORT": "9200", "SWITCHBOARD_API_KEY": "secret-token"},
            )
            self.assertEqual(cfg.port, 9200)
            self.assertEqual(cfg.starve_floor, 4500)
            self.assertEqual(cfg.api_key, "secret-token")
            self.assertEqual(cfg.measured_context, {"custom:7b": 131072})
            self.assertIn("acme/model-1", cfg.cloud_models)
            self.assertEqual(cfg.cloud_models["acme/model-1"]["base_url"], "https://api.acme.test")
            self.assertEqual(cfg.cloud_models["acme/model-1"]["api_key_env"], "ACME_KEY")

    def test_keystore_precedence_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dotenv_path = os.path.join(td, ".env")
            keys_path = os.path.join(td, "keys.json")
            with open(dotenv_path, "w", encoding="utf-8") as fh:
                fh.write("# comment\nexport DOTENV_KEY='from-dotenv'\nSHARED_KEY=\"quoted-dotenv\"\n")
            with open(keys_path, "w", encoding="utf-8") as fh:
                json.dump({"JSON_KEY": '"json-wrapped-secret"', "acme": "alias-secret"}, fh)

            ks = sb_mod.KeyStore(
                dotenv_file=dotenv_path,
                keys_file=keys_path,
                environ={"ENV_KEY": "from-env", "SHARED_KEY": "from-env-wins"},
            )
            self.assertEqual(ks.get("ENV_KEY"), "from-env")
            self.assertEqual(ks.get("SHARED_KEY"), "from-env-wins")
            self.assertEqual(ks.get("DOTENV_KEY"), "from-dotenv")
            self.assertEqual(ks.get("JSON_KEY"), "json-wrapped-secret")
            self.assertEqual(ks.get("MISSING_ENV", alias="acme"), "alias-secret")

            # Rotate on disk and confirm cached value stays until force=True
            with open(keys_path, "w", encoding="utf-8") as fh:
                json.dump({"JSON_KEY": "rotated-secret"}, fh)
            self.assertEqual(ks.get("JSON_KEY"), "json-wrapped-secret")
            self.assertEqual(ks.get("JSON_KEY", force=True), "rotated-secret")

            with self.assertRaises(KeyError):
                ks.get("NONEXISTENT_KEY")


# ── End-to-End Integration Tests (Loopback Mock Servers) ──────────────────────


class TestSwitchboardIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.claim_file = os.path.join(self.tmpdir.name, "gpu_claim.json")
        self.keys_file = os.path.join(self.tmpdir.name, "keys.json")
        with open(self.keys_file, "w", encoding="utf-8") as fh:
            json.dump({"CLOUD_KEY": "initial-cloud-key"}, fh)

        self.cloud_require_key = "initial-cloud-key"

        # ── Mock Cloud Server ──
        def cloud_chat(handler: http.server.BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            auth = rec["headers"].get("authorization", "")
            if auth != f"Bearer {self.cloud_require_key}":
                handler._send_json(401, {"error": "invalid api key"})
                return
            body = rec["body"]
            if body.get("stream"):
                handler.send_response(200)
                handler.send_header("Content-Type", "text/event-stream")
                handler.send_header("Connection", "close")
                handler.close_connection = True
                handler.end_headers()
                chunk = {
                    "id": "cloud-stream-1",
                    "object": "chat.completion.chunk",
                    "model": body["model"],
                    "choices": [{"index": 0, "delta": {"content": "cloud-ok"}, "finish_reason": "stop"}],
                }
                handler.wfile.write(b"data: " + json.dumps(chunk).encode("utf-8") + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")
                handler.wfile.flush()
                return
            handler._send_json(
                200,
                {
                    "id": "cloud-1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "echo_max_tokens": body.get("max_tokens"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "cloud-reply"}}],
                },
            )

        def cloud_responses(handler: http.server.BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            body = rec["body"]
            handler._send_json(
                200,
                {
                    "id": "resp-1",
                    "object": "response",
                    "model": body["model"],
                    "echo_max_output_tokens": body.get("max_output_tokens"),
                    "status": "completed",
                },
            )

        def cloud_rate_limited(handler: http.server.BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            handler._send_json(429, {"error": "rate limit exceeded"})

        self.cloud_mock = _MockServer(
            {
                ("POST", "/v1/chat/completions"): cloud_chat,
                ("POST", "/chat/completions"): cloud_chat,
                ("POST", "/v1/responses"): cloud_responses,
                ("POST", "/rate-limited/chat/completions"): cloud_rate_limited,
            }
        )

        # ── Mock Ollama Server ──
        def ollama_show(handler: http.server.BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            model = (rec["body"] or {}).get("model")
            caps_map = {
                "thinker:8b": ["completion", "thinking", "tools"],
                "plain:7b": ["completion", "vision"],
                "unmeasured:3b": ["completion"],
            }
            handler._send_json(200, {"capabilities": caps_map.get(model, [])})

        def ollama_v1_chat(handler: http.server.BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            body = rec["body"]
            if body["model"] not in ("thinker:8b", "plain:7b", "unmeasured:3b"):
                handler._send_json(404, {"error": f"model {body['model']!r} not found"})
                return
            handler._send_json(
                200,
                {
                    "id": "ollama-v1-1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "echo_max_tokens": body.get("max_tokens"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ollama-v1-ok"}}],
                },
            )

        def ollama_native_chat(handler: http.server.BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            body = rec["body"]
            if body.get("stream"):
                handler.send_response(200)
                handler.send_header("Content-Type", "application/x-ndjson")
                handler.send_header("Connection", "close")
                handler.close_connection = True
                handler.end_headers()
                lines = [
                    {"model": body["model"], "message": {"role": "assistant", "thinking": "step 1 "}, "done": False},
                    {"model": body["model"], "message": {"role": "assistant", "content": "answer"}, "done": False},
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "tool_calls": [{"function": {"name": "search", "arguments": {"q": "test"}}}],
                        },
                        "done": True,
                        "done_reason": "stop",
                        "prompt_eval_count": 12,
                        "eval_count": 7,
                    },
                ]
                for item in lines:
                    handler.wfile.write((json.dumps(item) + "\n").encode("utf-8"))
                    handler.wfile.flush()
                return

            omit_done_reason = any(
                "omit_done_reason" in str(m.get("content", "")) for m in (body.get("messages") or [])
            )
            want_tool = bool(body.get("tools")) and not omit_done_reason
            resp_obj: dict[str, Any] = {
                "model": body["model"],
                "message": {
                    "role": "assistant",
                    "content": "" if want_tool else "native-ok",
                    "thinking": "chain-of-thought",
                },
                "done": True,
                "prompt_eval_count": 20,
                "eval_count": 15,
            }
            if want_tool:
                resp_obj["message"]["tool_calls"] = [
                    {"function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}
                ]
            if not omit_done_reason:
                resp_obj["done_reason"] = "stop"
            handler._send_json(200, resp_obj)

        self.ollama_mock = _MockServer(
            {
                ("GET", "/api/tags"): (
                    200,
                    {
                        "models": [
                            {"name": "thinker:8b"},
                            {"name": "plain:7b"},
                            {"name": "unmeasured:3b"},
                        ]
                    },
                ),
                ("GET", "/api/ps"): (
                    200,
                    {"models": [{"name": "thinker:8b", "context_length": 65536}]},
                ),
                ("POST", "/api/show"): ollama_show,
                ("POST", "/v1/chat/completions"): ollama_v1_chat,
                ("POST", "/api/chat"): ollama_native_chat,
            }
        )

        # ── Mock vLLM Server (supports tools + vision, emits empty <think></think>) ──
        def vllm_chat(handler: http.server.BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            body = rec["body"]
            # Tools capability probe
            if body.get("tool_choice") == "required":
                handler._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "tool_calls": [
                                        {"function": {"name": "ping", "arguments": json.dumps({"msg": "hi"})}}
                                    ]
                                }
                            }
                        ]
                    },
                )
                return
            # Vision capability probe
            first_content = (body.get("messages") or [{}])[0].get("content")
            if isinstance(first_content, list):
                handler._send_json(200, {"choices": [{"message": {"content": "ok"}}]})
                return
            # Streaming reply with split empty <think></think>
            if body.get("stream"):
                handler.send_response(200)
                handler.send_header("Content-Type", "text/event-stream")
                handler.send_header("Connection", "close")
                handler.close_connection = True
                handler.end_headers()
                events = (
                    _sse_event(role="assistant", content="")
                    + _sse_event("<think>")
                    + _sse_event("\n\n")
                    + _sse_event("</think>")
                    + _sse_event("\n\n")
                    + _sse_event("Clean ")
                    + _sse_event("stream")
                    + [b"data: [DONE]\n", b"\n"]
                )
                for raw in events:
                    handler.wfile.write(raw)
                    handler.wfile.flush()
                return
            # Non-streaming reply
            prompt = str(first_content or "")
            reply = (
                "<think>real reasoning</think>Answer"
                if "keep_think" in prompt
                else "<think>\n\n</think>\n\nClean reply"
            )
            handler._send_json(
                200,
                {
                    "id": "vllm-1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
                },
            )

        self.vllm_mock = _MockServer(
            {
                ("GET", "/v1/models"): (200, {"data": [{"id": "local-qwen", "max_model_len": 131072}]}),
                ("POST", "/v1/chat/completions"): vllm_chat,
            }
        )

        # ── Mock llama.cpp Server (reports meta.n_ctx, rejects vision, chat-only) ──
        def llamacpp_chat(handler: http.server.BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            body = rec["body"]
            first_content = (body.get("messages") or [{}])[0].get("content")
            if isinstance(first_content, list):
                handler._send_json(500, {"error": {"message": "image input is not supported"}})
                return
            handler._send_json(
                200,
                {"choices": [{"message": {"role": "assistant", "content": "chat-only"}}]},
            )

        self.llamacpp_mock = _MockServer(
            {
                ("GET", "/v1/models"): (200, {"data": [{"id": "local-llama", "meta": {"n_ctx": 32768}}]}),
                ("POST", "/v1/chat/completions"): llamacpp_chat,
            }
        )

        # ── Start Switchboard on ephemeral loopback port ──
        self.config = sb_mod.SwitchboardConfig(
            host="127.0.0.1",
            port=0,
            ollama_url=self.ollama_mock.url,
            vllm_ports=[self.vllm_mock.port, self.llamacpp_mock.port],
            starve_floor=6000,
            local_gpu_claim_file=self.claim_file,
            keys_file=self.keys_file,
            measured_context={"thinker:8b": 262144, "plain:7b": 128000},
            cloud_models={
                "mock/plain": {
                    "base_url": self.cloud_mock.url,
                    "upstream": "upstream-plain",
                    "api_key_env": "CLOUD_KEY",
                    "starves": False,
                    "vision": True,
                    "tools": True,
                    "context_length": 500000,
                    "context_length_source": "published (mock docs)",
                },
                "mock/starving": {
                    "base_url": self.cloud_mock.url,
                    "chat_suffix": "/chat/completions",
                    "upstream": "upstream-starving",
                    "api_key_env": "CLOUD_KEY",
                    "starves": True,
                    "vision": True,
                    "tools": True,
                },
                "mock/missing-key": {
                    "base_url": self.cloud_mock.url,
                    "upstream": "upstream-nokey",
                    "api_key_env": "DOES_NOT_EXIST_KEY",
                    "starves": False,
                },
                "mock/rate-limited": {
                    "base_url": self.cloud_mock.url,
                    "chat_suffix": "/rate-limited/chat/completions",
                    "upstream": "upstream-rl",
                    "api_key_env": "CLOUD_KEY",
                    "starves": False,
                },
            },
        )
        self.key_store = sb_mod.KeyStore(keys_file=self.keys_file, environ={})
        self.switchboard = sb_mod.Switchboard(self.config, key_store=self.key_store)
        self.server = sb_mod.create_server(switchboard=self.switchboard)
        self.port = self.server.server_address[1]
        self.server_thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self.server_thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(timeout=2)
        self.cloud_mock.close()
        self.ollama_mock.close()
        self.vllm_mock.close()
        self.llamacpp_mock.close()
        self.tmpdir.cleanup()

    # ── Feature 0: Health, Routing, Auth ──

    def test_health_and_unknown_routes(self) -> None:
        status, _, raw = _http_request(self.port, "GET", "/health")
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertEqual(data["service"], "llm-switchboard")
        self.assertEqual(data["kind"], "llm-switchboard")
        self.assertTrue(data["ready"])
        self.assertFalse(data["auth_required"])

        status404, _, raw404 = _http_request(self.port, "GET", "/v1/unknown")
        self.assertEqual(status404, 404)
        self.assertEqual(json.loads(raw404)["error"]["type"], "not_found")

    def test_optional_bearer_auth(self) -> None:
        self.config.api_key = "top-secret-bearer"
        try:
            # /health stays accessible for liveness checks
            status_h, _, raw_h = _http_request(self.port, "GET", "/health")
            self.assertEqual(status_h, 200)
            self.assertTrue(json.loads(raw_h)["auth_required"])

            # Missing header -> 401
            status_m, hdrs_m, raw_m = _http_request(self.port, "GET", "/v1/models")
            self.assertEqual(status_m, 401)
            self.assertEqual(hdrs_m.get("www-authenticate"), "Bearer")
            self.assertEqual(json.loads(raw_m)["error"]["type"], "unauthorized")

            # Wrong token -> 401
            status_w, _, _ = _http_request(
                self.port,
                "POST",
                "/v1/chat/completions",
                body={"model": "mock/plain", "messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": "Bearer wrong-token"},
            )
            self.assertEqual(status_w, 401)

            # Correct token -> 200
            status_ok, _, _ = _http_request(
                self.port,
                "POST",
                "/v1/chat/completions",
                body={"model": "mock/plain", "messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": "Bearer top-secret-bearer"},
            )
            self.assertEqual(status_ok, 200)
        finally:
            self.config.api_key = None

    # ── Feature 1: Structural Local/Cloud Isolation & GPU Claim Gate ──

    def test_structural_cloud_isolation_under_active_gpu_claim(self) -> None:
        with open(self.claim_file, "w", encoding="utf-8") as fh:
            json.dump({"holder": "bench-job-1", "reason": "exclusive benchmark"}, fh)

        # 1. Local Ollama without X-GPU-Holder -> 503 gpu_claimed
        st_local, _, raw_local = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "plain:7b", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_local, 503)
        err_local = json.loads(raw_local)["error"]
        self.assertEqual(err_local["type"], "gpu_claimed")
        self.assertEqual(err_local["holder"], "bench-job-1")
        self.assertIn("X-GPU-Holder", err_local["message"])
        self.assertIn("Cloud models are unaffected", err_local["message"])

        # 2. Wrong X-GPU-Holder -> 503 naming both sides
        st_wrong, _, raw_wrong = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "plain:7b", "messages": [{"role": "user", "content": "hi"}]},
            headers={"X-GPU-Holder": "other-job"},
        )
        self.assertEqual(st_wrong, 503)
        self.assertIn("other-job", json.loads(raw_wrong)["error"]["message"])

        # 3. Matching X-GPU-Holder -> allowed
        st_match, _, _ = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "plain:7b", "messages": [{"role": "user", "content": "hi"}]},
            headers={"X-GPU-Holder": "bench-job-1"},
        )
        self.assertEqual(st_match, 200)

        # 4. Cloud call with NO X-GPU-Holder succeeds unimpeded
        ollama_count_before = len(self.ollama_mock.requests)
        st_cloud, _, raw_cloud = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "mock/plain", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_cloud, 200)
        self.assertEqual(json.loads(raw_cloud)["model"], "upstream-plain")
        self.assertEqual(len(self.ollama_mock.requests), ollama_count_before)

        # 5. Unserved vLLM model still reports model_not_served ahead of claim gate
        st_unserved, _, raw_unserved = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "vllm/not-loaded", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_unserved, 503)
        self.assertEqual(json.loads(raw_unserved)["error"]["type"], "model_not_served")

    def test_gpu_claim_fails_open_on_corrupt_file(self) -> None:
        with open(self.claim_file, "w", encoding="utf-8") as fh:
            fh.write("{not valid json")
        status, _, _ = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "plain:7b", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)

    # ── Feature 2: Measured STARVE_FLOOR ──

    def test_starve_floor_raises_underbudgeted_and_preserves_higher(self) -> None:
        # Cloud starving model with low max_tokens -> raised to 6000
        st1, hdrs1, raw1 = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "mock/starving", "max_tokens": 128, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st1, 200)
        self.assertEqual(json.loads(raw1)["echo_max_tokens"], 6000)
        self.assertIn("128->6000", hdrs1.get("x-switchboard-max-tokens-raised", ""))

        # Cloud starving model with omitted max_tokens -> raised to 6000
        st2, hdrs2, raw2 = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "mock/starving", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st2, 200)
        self.assertEqual(json.loads(raw2)["echo_max_tokens"], 6000)
        self.assertIn("None->6000", hdrs2.get("x-switchboard-max-tokens-raised", ""))

        # Caller max_tokens > STARVE_FLOOR -> kept untouched, no header
        st3, hdrs3, raw3 = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "mock/starving", "max_tokens": 9000, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st3, 200)
        self.assertEqual(json.loads(raw3)["echo_max_tokens"], 9000)
        self.assertNotIn("x-switchboard-max-tokens-raised", hdrs3)

        # Non-starving model with low max_tokens -> untouched
        st4, hdrs4, raw4 = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "mock/plain", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st4, 200)
        self.assertEqual(json.loads(raw4)["echo_max_tokens"], 64)
        self.assertNotIn("x-switchboard-max-tokens-raised", hdrs4)

        # Local Ollama model with "thinking" capability -> raised
        st5, hdrs5, raw5 = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "thinker:8b", "max_tokens": 256, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st5, 200)
        self.assertEqual(json.loads(raw5)["echo_max_tokens"], 6000)
        self.assertIn("256->6000", hdrs5.get("x-switchboard-max-tokens-raised", ""))

        # Non-numeric / bool max_tokens -> 400 bad_request
        for bad in ("100", True):
            st_bad, _, raw_bad = _http_request(
                self.port,
                "POST",
                "/v1/chat/completions",
                body={"model": "mock/plain", "max_tokens": bad, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(st_bad, 400)
            self.assertEqual(json.loads(raw_bad)["error"]["type"], "bad_request")

    def test_responses_endpoint_pure_passthrough(self) -> None:
        st, hdrs, raw = _http_request(
            self.port,
            "POST",
            "/v1/responses",
            body={"model": "mock/starving", "max_output_tokens": 64, "input": "hello"},
        )
        self.assertEqual(st, 200)
        data = json.loads(raw)
        self.assertEqual(data["model"], "upstream-starving")
        self.assertEqual(data["echo_max_output_tokens"], 64)
        self.assertNotIn("x-switchboard-max-tokens-raised", hdrs)

    # ── Feature 3: Served-not-card Context Introspection & Local Probes ──

    def test_served_not_card_context_and_vllm_capability_probes(self) -> None:
        st, _, raw = _http_request(self.port, "GET", "/v1/models")
        self.assertEqual(st, 200)
        by_id = {item["id"]: item for item in json.loads(raw)["data"]}

        # Ollama loaded in /api/ps -> live value (65536) outranks measured_context (262144)
        thinker = by_id["thinker:8b"]
        self.assertEqual(thinker["context_length"], 65536)
        self.assertEqual(thinker["context_length_source"], "live (/api/ps)")
        self.assertTrue(thinker["starves"])
        self.assertFalse(thinker["exclusive"])

        # Ollama unloaded but in measured_context -> config value
        plain = by_id["plain:7b"]
        self.assertEqual(plain["context_length"], 128000)
        self.assertEqual(plain["context_length_source"], "measured table (config)")
        self.assertTrue(plain["vision"])
        self.assertFalse(plain["starves"])

        # Ollama unloaded and unmeasured -> context_length ABSENT
        unmeasured = by_id["unmeasured:3b"]
        self.assertNotIn("context_length", unmeasured)
        self.assertNotIn("context_length_source", unmeasured)

        # vLLM server: max_model_len + tools True + vision True + exclusive True
        vllm_m = by_id["vllm/local-qwen"]
        self.assertEqual(vllm_m["context_length"], 131072)
        self.assertEqual(vllm_m["max_model_len"], 131072)
        self.assertEqual(vllm_m["context_length_source"], "live (vllm /v1/models)")
        self.assertEqual(vllm_m["capabilities"], ["tools"])
        self.assertTrue(vllm_m["vision"])
        self.assertTrue(vllm_m["exclusive"])

        # llama.cpp server: meta.n_ctx + tools False + vision False
        llama_m = by_id["vllm/local-llama"]
        self.assertEqual(llama_m["context_length"], 32768)
        self.assertEqual(llama_m["capabilities"], [])
        self.assertFalse(llama_m["vision"])

        # Cloud models: explicit provenance when set, absent when unset
        self.assertEqual(by_id["mock/plain"]["context_length"], 500000)
        self.assertEqual(by_id["mock/plain"]["context_length_source"], "published (mock docs)")
        self.assertFalse(by_id["mock/plain"]["exclusive"])
        self.assertNotIn("context_length", by_id["mock/starving"])

    def test_ollama_exact_match_only_never_substitutes(self) -> None:
        # Vendor prefix stripped deterministically for exact tag
        st_ok, _, raw_ok = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "vendor/plain:7b", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_ok, 200)
        self.assertEqual(json.loads(raw_ok)["model"], "plain:7b")

        # Typo sibling is NOT silently mapped to plain:7b; Ollama returns 404
        st_404, _, raw_404 = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "plain:99b-fake", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_404, 404)
        self.assertIn("plain:99b-fake", json.loads(raw_404)["error"]["message"])

    # ── Feature 4: Empty <think></think> Filter (vLLM stream & non-stream) ──

    def test_vllm_empty_think_stripped_non_stream_and_stream(self) -> None:
        # Non-stream empty block stripped
        st1, _, raw1 = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "vllm/local-qwen", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st1, 200)
        self.assertEqual(json.loads(raw1)["choices"][0]["message"]["content"], "Clean reply")

        # Non-stream real reasoning preserved
        st2, _, raw2 = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "vllm/local-qwen", "messages": [{"role": "user", "content": "keep_think"}]},
        )
        self.assertEqual(st2, 200)
        self.assertEqual(
            json.loads(raw2)["choices"][0]["message"]["content"],
            "<think>real reasoning</think>Answer",
        )

        # Streaming empty block split across deltas stripped
        st3, hdrs3, raw3 = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "vllm/local-qwen", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st3, 200)
        self.assertEqual(hdrs3.get("connection"), "close")
        self.assertEqual(_extract_sse_text([raw3]), "Clean stream")
        self.assertIn(b"data: [DONE]", raw3)

    # ── Feature 5: Ollama Graded reasoning_effort & Tool-Call NDJSON->SSE Bridge ──

    def test_ollama_effort_non_stream_with_tools_and_seed(self) -> None:
        req_body = {
            "model": "thinker:8b",
            "reasoning_effort": "medium",
            "max_tokens": 512,
            "temperature": 0.2,
            "seed": 42,
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_prev",
                            "type": "function",
                            "function": {"name": "prev_tool", "arguments": '{"a": 1}'},
                        }
                    ],
                },
                {"role": "tool", "content": "ok"},
            ],
        }
        st, hdrs, raw = _http_request(self.port, "POST", "/v1/chat/completions", body=req_body)
        self.assertEqual(st, 200)
        self.assertIn("medium", hdrs.get("x-switchboard-effort-translated", ""))
        self.assertIn("512->6000", hdrs.get("x-switchboard-max-tokens-raised", ""))

        # Verify native /api/chat payload received translated fields
        native_reqs = [r for r in self.ollama_mock.requests if r["path"] == "/api/chat"]
        self.assertEqual(len(native_reqs), 1)
        sent = native_reqs[0]["body"]
        self.assertEqual(sent["think"], "medium")
        self.assertEqual(sent["options"]["num_predict"], 6000)
        self.assertEqual(sent["options"]["temperature"], 0.2)
        self.assertEqual(sent["options"]["seed"], 42)
        self.assertEqual(sent["messages"][1]["tool_calls"][0]["function"]["arguments"], {"a": 1})
        self.assertEqual(len(sent["tools"]), 1)

        # Verify OpenAI-shaped response
        resp = json.loads(raw)
        choice = resp["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["reasoning"], "chain-of-thought")
        tc = choice["message"]["tool_calls"][0]
        self.assertEqual(tc["type"], "function")
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"city": "Tokyo"})
        self.assertEqual(resp["usage"], {"prompt_tokens": 20, "completion_tokens": 15})

    def test_ollama_effort_preserves_null_done_reason(self) -> None:
        st, _, raw = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "plain:7b",
                "reasoning_effort": "low",
                "messages": [{"role": "user", "content": "omit_done_reason"}],
            },
        )
        self.assertEqual(st, 200)
        self.assertIsNone(json.loads(raw)["choices"][0]["finish_reason"])

    def test_ollama_effort_stream_ndjson_to_openai_sse(self) -> None:
        st, hdrs, raw = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "plain:7b",
                "reasoning_effort": "high",
                "stream": True,
                "messages": [{"role": "user", "content": "search"}],
            },
        )
        self.assertEqual(st, 200)
        self.assertIn("high", hdrs.get("x-switchboard-effort-translated", ""))
        self.assertEqual(hdrs.get("connection"), "close")
        self.assertEqual(hdrs.get("content-type"), "text/event-stream")

        events = []
        saw_done = False
        for line in raw.decode("utf-8").splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                saw_done = True
            else:
                events.append(json.loads(payload))
        self.assertTrue(saw_done)
        self.assertEqual(events[0]["choices"][0]["delta"]["reasoning"], "step 1 ")
        self.assertEqual(events[1]["choices"][0]["delta"]["content"], "answer")
        self.assertEqual(events[2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(events[2]["choices"][0]["delta"]["tool_calls"][0]["index"], 0)
        self.assertEqual(
            json.loads(events[2]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]),
            {"q": "test"},
        )
        self.assertEqual(events[2]["usage"], {"prompt_tokens": 12, "completion_tokens": 7})

    def test_ollama_effort_none_uses_plain_v1_path(self) -> None:
        st, hdrs, raw = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "plain:7b",
                "reasoning_effort": "none",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        self.assertEqual(st, 200)
        self.assertNotIn("x-switchboard-effort-translated", hdrs)
        self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "ollama-v1-ok")

    # ── Feature 6: Explicit Connection: close & TCP EOF on unchunked SSE ──

    def test_sse_connection_closes_cleanly_at_eof(self) -> None:
        payload = json.dumps(
            {"model": "mock/plain", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Connection: keep-alive\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
            + payload
        )
        with socket.create_connection(("127.0.0.1", self.port), timeout=3) as sock:
            sock.sendall(req)
            chunks = []
            while True:
                part = sock.recv(4096)
                if not part:
                    break
                chunks.append(part)
        full = b"".join(chunks).decode("utf-8")
        header_block, _, body_block = full.partition("\r\n\r\n")
        self.assertIn("Connection: close", header_block)
        self.assertIn("cloud-ok", body_block)
        self.assertIn("data: [DONE]", body_block)

    # ── Key Rotation & Error Taxonomy ──

    def test_key_missing_and_401_retry_on_rotation(self) -> None:
        # Missing key -> 503 key_unavailable (local fault; upstream never hit)
        cloud_before = len(self.cloud_mock.requests)
        st_miss, _, raw_miss = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "mock/missing-key", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_miss, 503)
        err = json.loads(raw_miss)["error"]
        self.assertEqual(err["type"], "key_unavailable")
        self.assertIn("LOCAL", err["message"])
        self.assertEqual(len(self.cloud_mock.requests), cloud_before)

        # Prime cache with initial key, then rotate on provider + disk -> 401 triggers 1 reload & succeeds
        st_init, _, _ = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "mock/plain", "messages": [{"role": "user", "content": "prime"}]},
        )
        self.assertEqual(st_init, 200)

        self.cloud_require_key = "rotated-cloud-key"
        with open(self.keys_file, "w", encoding="utf-8") as fh:
            json.dump({"CLOUD_KEY": "rotated-cloud-key"}, fh)

        st_rot, _, raw_rot = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "mock/plain", "messages": [{"role": "user", "content": "after-rotate"}]},
        )
        self.assertEqual(st_rot, 200)
        self.assertEqual(json.loads(raw_rot)["choices"][0]["message"]["content"], "cloud-reply")

    def test_upstream_http_error_passthrough(self) -> None:
        st, _, raw = _http_request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body={"model": "mock/rate-limited", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st, 429)
        self.assertEqual(json.loads(raw)["error"]["type"], "upstream_error")

    # ── Optional Egress Redactor Hook ──

    def test_optional_egress_redactor_hook(self) -> None:
        class DummyRedactor:
            @staticmethod
            def redact_response_obj(obj: Any, *, model: str, path: str) -> tuple[Any, list[str]]:
                text = json.dumps(obj).replace("cloud-reply", "[REDACTED:secret]")
                return json.loads(text), ["secret"]

            class SSERedactor:
                def __init__(self, *, model: str, path: str) -> None:
                    self.model = model
                    self.path = path

                def feed(self, chunk: bytes) -> bytes:
                    return chunk.replace(b"cloud-ok", b"[REDACTED:stream_secret]")

                def finish(self) -> bytes:
                    return b""

        self.switchboard.egress_redactor = DummyRedactor()
        try:
            st_ns, _, raw_ns = _http_request(
                self.port,
                "POST",
                "/v1/chat/completions",
                body={"model": "mock/plain", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(st_ns, 200)
            self.assertEqual(json.loads(raw_ns)["choices"][0]["message"]["content"], "[REDACTED:secret]")

            st_s, _, raw_s = _http_request(
                self.port,
                "POST",
                "/v1/chat/completions",
                body={"model": "mock/plain", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(st_s, 200)
            self.assertIn(b"[REDACTED:stream_secret]", raw_s)
            self.assertNotIn(b"cloud-ok", raw_s)
        finally:
            self.switchboard.egress_redactor = None


if __name__ == "__main__":
    unittest.main()
