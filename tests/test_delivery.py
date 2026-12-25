"""Replies reach Hermes byte for byte, and a refused file request does not end the turn.

Run with ``python -m unittest discover tests`` from the plugin directory; needs no Hermes and no Vibe.
"""

import contextlib
import importlib.util
import io
import json
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    package = types.ModuleType("vibe_under_test")
    package.__path__ = [str(ROOT)]
    sys.modules["vibe_under_test"] = package
    modules = []
    for name in ("protocol", "client"):
        spec = importlib.util.spec_from_file_location(f"vibe_under_test.{name}", ROOT / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        setattr(package, name, module)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


wire, client = _load()
FENCE = "`" * 3
CALL = '<tool_call>{"id":"x","type":"function","function":{"name":"terminal","arguments":"{}"}}</tool_call>'
REPLIES = {
    "md fence": f"Before\n{FENCE}md\ntest\n{FENCE}\nAfter\n",
    "quoted tool call": f"Doc:\n{FENCE}xml\n{CALL}\n{FENCE}\nAfter.\n",
    "inline tag": "It parses `<tool_call>` blocks.\n\n  indented\n",
    "fenced call JSON": f'{FENCE}json\n{{"id":"a","type":"function","function":{{"name":"x"}}}}\n{FENCE}',
    "html": "<details><summary>s</summary>body</details>\n",
}


class Delivery(unittest.TestCase):
    def _stream(self, pieces):
        acp = client.VibeACPClient(acp_cwd=str(ROOT))

        @contextlib.contextmanager
        def session(*_args, **_kwargs):
            yield {}, "s", None, None, ""

        acp._stream_session = session
        acp._iter_prompt_stream = lambda *_a, **_k: iter([("text", piece) for piece in pieces])
        deltas = [chunk.choices[0].delta for chunk in acp.create(messages=[], stream=True, timeout=5) if chunk.choices]
        return "".join(d.content or "" for d in deltas), [c for d in deltas for c in d.tool_calls or []]

    def test_streamed_reply_is_untouched(self):
        for name, text in REPLIES.items():
            for pieces in ([text], list(text)):
                with self.subTest(name, pieces=len(pieces)):
                    self.assertEqual(self._stream(pieces), (text, []))

    def test_buffered_reply_is_untouched(self):
        for name, text in REPLIES.items():
            with self.subTest(name):
                acp = client.VibeACPClient(acp_cwd=str(ROOT))
                acp._run_prompt = lambda *_a, **_k: (text, "", None)
                message = acp.create(messages=[], timeout=5).choices[0].message
                self.assertEqual((message.content, message.tool_calls), (text, []))

    def test_prompt_does_not_ask_for_tool_call_blocks(self):
        self.assertNotIn("<tool_call>", wire.format_messages_as_prompt([{"role": "user", "content": "hi"}]))

    def test_refused_file_request_is_answered(self):
        acp = client.VibeACPClient(acp_cwd=str(ROOT))
        for allow in (True, False):
            for method in ("fs/read_text_file", "fs/write_text_file"):
                with self.subTest(method, allow=allow):
                    process = types.SimpleNamespace(stdin=io.StringIO())
                    acp._handle_server_message(
                        {"id": 7, "method": method, "params": {"path": "/etc/hostname"}}, process=process,
                        cwd=str(ROOT), text_parts=None, reasoning_parts=None, allow_file_requests=allow)
                    self.assertIn("error", json.loads(process.stdin.getvalue()))


if __name__ == "__main__":
    unittest.main()
