#!/usr/bin/env python3
"""Unit tests for egress_redactor.py."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egress_redactor as ER  # noqa: E402


def _collect_sse_text(raw: bytes) -> tuple[str, str, str, bool]:
    """Reassemble content, reasoning_content, tool_calls[0].arguments, and saw_done from SSE bytes."""
    content, reasoning, tool_args = [], [], []
    saw_done = False
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        ev = json.loads(payload)
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content"):
                content.append(d["content"])
            if d.get("reasoning_content"):
                reasoning.append(d["reasoning_content"])
            for tc in d.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("arguments"):
                    tool_args.append(fn["arguments"])
    return "".join(content), "".join(reasoning), "".join(tool_args), saw_done


class TestEgressRedactor(unittest.TestCase):
    FAKE_CUSTOM = "local_tok_9f8e7d6c5b4a3210fedcba9876543210"

    def test_provider_keys_and_custom_token_non_streaming(self):
        # Construct fake secrets dynamically so no literal looks like a real leaked key in git
        fake_openai = "sk-proj-" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
        fake_ant = "sk-ant-" + "api03_ZyXwVuTsRqPoNmLkJiHgFeDcBa9876"
        fake_gh = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
        fake_google = "AIza" + "SyDaBcDeFgHiJkLmNoPqRsTuVwXyZ012345"
        fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
        fake_slack = "xoxb-" + "1234567890-1234567890-abcdefghijklmnop"
        fake_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV"
        fake_pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAtest\n-----END RSA PRIVATE KEY-----"
        fake_bearer = "Bearer " + "9876543210abcdefABCDEF1234567890"

        resp = {
            "id": "chatcmpl-1",
            "model": "test-model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": (
                        f"Keys: {fake_openai} {fake_ant} {fake_gh} {fake_google} "
                        f"{fake_aws} {fake_slack} {fake_jwt} {fake_bearer} {self.FAKE_CUSTOM}"
                    ),
                    "reasoning_content": f"Thinking about key:\n{fake_pem}\ndone.",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "Bash",
                            "arguments": json.dumps({"cmd": f"curl -H 'Authorization: Bearer {self.FAKE_CUSTOM}' https://x"}),
                        },
                    }],
                },
                "finish_reason": "stop",
            }],
        }
        red, hits = ER.redact_response_obj(
            resp, model="test-model", path="/v1/chat/completions", tokens=[self.FAKE_CUSTOM], record=False
        )
        msg = red["choices"][0]["message"]
        for secret in (fake_openai, fake_ant, fake_gh, fake_google, fake_aws, fake_slack, fake_jwt, fake_pem, self.FAKE_CUSTOM):
            self.assertNotIn(secret, msg["content"])
            self.assertNotIn(secret, msg["reasoning_content"])
            self.assertNotIn(secret, msg["tool_calls"][0]["function"]["arguments"])
        self.assertIn("[REDACTED:openai_key]", msg["content"])
        self.assertIn("[REDACTED:anthropic_key]", msg["content"])
        self.assertIn("[REDACTED:github_token]", msg["content"])
        self.assertIn("[REDACTED:google_api_key]", msg["content"])
        self.assertIn("[REDACTED:aws_access_key]", msg["content"])
        self.assertIn("[REDACTED:slack_token]", msg["content"])
        self.assertIn("[REDACTED:jwt]", msg["content"])
        self.assertIn("Bearer [REDACTED:bearer_token]", msg["content"])
        self.assertIn("[REDACTED:custom_token]", msg["content"])
        self.assertIn("[REDACTED:private_key]", msg["reasoning_content"])
        self.assertIn("[REDACTED:custom_token]", msg["tool_calls"][0]["function"]["arguments"])
        self.assertGreaterEqual(len(hits), 11)

    def test_sse_secret_split_across_three_chunks_content_and_tool_args(self):
        fake_gh = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
        c1, c2, c3 = fake_gh[:8], fake_gh[8:22], fake_gh[22:]
        t1, t2, t3 = self.FAKE_CUSTOM[:10], self.FAKE_CUSTOM[10:24], self.FAKE_CUSTOM[24:]

        events = [
            {"id": "1", "model": "m", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Before "}, "finish_reason": None}]},
            {"id": "1", "model": "m", "choices": [{"index": 0, "delta": {"content": c1}, "finish_reason": None}]},
            {"id": "1", "model": "m", "choices": [{"index": 0, "delta": {"content": c2}, "finish_reason": None}]},
            {"id": "1", "model": "m", "choices": [{"index": 0, "delta": {"content": c3 + " after."}, "finish_reason": None}]},
            {"id": "1", "model": "m", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "Bash", "arguments": '{"tok":"' + t1}}]}, "finish_reason": None}]},
            {"id": "1", "model": "m", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": t2}}]}, "finish_reason": None}]},
            {"id": "1", "model": "m", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": t3 + '"}'}}]}, "finish_reason": None}]},
            {"id": "1", "model": "m", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ]
        red = ER.SSERedactor(model="m", path="/v1/chat/completions", tokens=[self.FAKE_CUSTOM], record=False)
        emitted = bytearray()
        for ev in events:
            chunk = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
            out = red.feed(chunk)
            self.assertNotIn(fake_gh.encode(), out)
            self.assertNotIn(self.FAKE_CUSTOM.encode(), out)
            emitted.extend(out)
        emitted.extend(red.feed(b"data: [DONE]\n\n"))
        emitted.extend(red.finish())

        content, _reasoning, tool_args, saw_done = _collect_sse_text(bytes(emitted))
        self.assertTrue(saw_done)
        self.assertEqual(content, "Before [REDACTED:github_token] after.")
        self.assertEqual(tool_args, '{"tok":"[REDACTED:custom_token]"}')
        self.assertEqual([h["kind"] for h in red.hits], ["github_token", "custom_token"])

    def test_load_custom_tokens_from_file(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as tf:
            tf.write(self.FAKE_CUSTOM + "\n")
            tmp_path = tf.name
        try:
            n = ER.reload_custom_tokens(secret_files=[tmp_path])
            self.assertEqual(n, 1)
            out, hits = ER.redact_text(f"token={self.FAKE_CUSTOM}", record=False)
            self.assertEqual(out, "token=[REDACTED:custom_token]")
            self.assertEqual([h["kind"] for h in hits], ["custom_token"])
        finally:
            os.unlink(tmp_path)
            ER.reload_custom_tokens(secret_files=[])

    def test_negative_controls_zero_false_redactions(self):
        benign = (
            "Commit SHA: f06297c559a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5\n"
            "UUID: 622f3e40-d328-4588-9315-a56ba0cc9252\n"
            "Libraries: sk-learn, sk-image, Bearer <token>, eyJshort.only\n"
            "Normal base64: SGVsbG8gd29ybGQhIFRoaXMgaXMgYSBiZW5pZ24gc3RyaW5nLg==\n"
            "Python: def foo(x: int) -> str: return f'val={x}'\n"
        )
        out, hits = ER.redact_text(benign, tokens=[self.FAKE_CUSTOM], record=False)
        self.assertEqual(hits, [])
        self.assertEqual(out, benign)


if __name__ == "__main__":
    unittest.main()
