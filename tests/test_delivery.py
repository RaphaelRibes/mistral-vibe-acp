"""End-to-end checks of the client against ``fake_acp.py``.

Run with ``python -m unittest discover tests`` from the plugin directory; needs no Hermes and no Vibe.
"""

import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
FAKE = str(Path(__file__).resolve().parent / "fake_acp.py")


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
client._PROMPT_RETRY_BASE = 0.01
FENCE = "`" * 3
CALL = '<tool_call>{"id":"x","type":"function","function":{"name":"terminal","arguments":"{}"}}</tool_call>'
REPLIES = {
    "md fence": f"Before\n{FENCE}md\ntest\n{FENCE}\nAfter\n",
    "quoted tool call": f"Doc:\n{FENCE}xml\n{CALL}\n{FENCE}\nAfter.\n",
    "inline tag": "It parses `<tool_call>` blocks.\n\n  indented\n",
    "html": "<details><summary>s</summary>body</details>\n",
}


class ClientTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(client._shutdown_pool)
        self.dir = Path(directory.name).resolve()
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(wire.PERMISSION_ENV, None)

    def acp(self, cwd=None, *flags):
        return client.VibeACPClient(command=sys.executable, args=[FAKE, *flags], acp_cwd=str(cwd or self.dir))

    def ask(self, order, acp=None, **kwargs):
        messages = [{"role": "user", "content": json.dumps(order)}]
        return (acp or self.acp()).create(messages=messages, timeout=20, **kwargs)

    def text(self, order, acp=None):
        return self.ask(order, acp).choices[0].message.content

    def project(self, name):
        path = self.dir / name
        path.mkdir()
        (path / "file.txt").write_text(name)
        return path

    def test_reply_is_untouched(self):
        for name, reply in REPLIES.items():
            for pieces in ([reply], list(reply)):
                with self.subTest(name, pieces=len(pieces)):
                    message = self.ask({"reply": pieces}).choices[0].message
                    self.assertEqual((message.content, message.tool_calls), (reply, []))
                    chunks = list(self.ask({"reply": pieces}, stream=True))
                    deltas = [chunk.choices[0].delta for chunk in chunks if chunk.choices]
                    self.assertEqual("".join(delta.content or "" for delta in deltas), reply)
                    self.assertFalse([delta for delta in deltas if delta.tool_calls])
                    self.assertEqual(chunks[-1].usage.total_tokens, 10)

    def test_prompt_does_not_ask_for_tool_call_blocks(self):
        self.assertNotIn("<tool_call>", wire.format_messages_as_prompt([{"role": "user", "content": "hi"}]))

    def test_session_is_in_ask_mode_unless_approved(self):
        self.assertEqual(self.text({"mode": 1}), "ask")
        os.environ[wire.PERMISSION_ENV] = "approve"
        self.assertEqual(self.text({"mode": 1}), "accept-edits")

    def test_no_prompt_is_sent_when_ask_mode_is_missing(self):
        with self.assertRaisesRegex(RuntimeError, "offers no 'ask' mode"):
            self.text({"reply": ["x"]}, self.acp(None, "--no-ask"))
        self.assertEqual(self.acp(None, "--no-ask").list_models(), [])

    def test_file_write_needs_approval(self):
        target = self.dir / "new.txt"
        self.assertIn("declined", self.text({"write": str(target)}))
        self.assertFalse(target.exists())
        os.environ[wire.PERMISSION_ENV] = "approve"
        self.text({"write": str(target)})
        self.assertTrue(target.exists())

    def test_approval_picks_the_narrowest_grant(self):
        os.environ[wire.PERMISSION_ENV] = "approve"
        options = [{"optionId": "always", "kind": "allow_always"}, {"optionId": "once", "kind": "allow_once"}]
        self.assertEqual(self.acp()._permission_result({"options": options})["outcome"]["optionId"], "once")
        self.assertEqual(self.acp()._permission_result({"options": [{"kind": "reject_once"}]}),
                         {"outcome": {"outcome": "cancelled"}})

    def test_projects_do_not_share_a_process(self):
        one, two = self.project("one"), self.project("two")
        self.assertIn('"one"', self.text({"read": str(one / "file.txt")}, self.acp(one)))
        self.assertIn("outside the session cwd", self.text({"read": str(one / "file.txt")}, self.acp(two)))
        self.assertIn('"two"', self.text({"read": str(two / "file.txt")}, self.acp(two)))

    def test_pool_reuses_a_process_and_drops_the_oldest(self):
        folders = [self.project(name) for name in ("one", "two", "three")]
        self.text({"reply": ["x"]}, self.acp(folders[0]))
        first = client._POOL[0].proc
        self.text({"reply": ["x"]}, self.acp(folders[0]))
        self.assertIs(client._POOL[0].proc, first)
        for folder in folders[1:]:
            self.text({"reply": ["x"]}, self.acp(folder))
        self.assertEqual([warm.cwd for warm in client._POOL], [str(folder) for folder in folders[1:]])
        self.assertIsNotNone(first.poll())

    def test_close_stops_a_turn_on_a_reused_process(self):
        self.text({"reply": ["x"]})
        process = client._POOL[0].proc
        acp, errors = self.acp(), []

        def run():
            try:
                self.ask({"hang": 1}, acp)
            except RuntimeError as exc:
                errors.append(exc)

        turn = threading.Thread(target=run)
        turn.start()
        time.sleep(0.5)
        acp.close()
        turn.join(timeout=5)
        self.assertFalse(turn.is_alive())
        self.assertIsNotNone(process.poll())
        self.assertEqual((len(errors), client._POOL), (1, []))

    def test_dropped_connection(self):
        order = {"fail_once": str(self.dir / "failed")}
        self.assertEqual(self.text(order), "whole answer")
        os.unlink(order["fail_once"])
        with self.assertRaisesRegex(RuntimeError, "connection reset by peer"):
            list(self.ask(order, stream=True))

    def test_exhausted_retries_report_the_cause(self):
        self.assertIn("refused", wire.exhausted_message(5, RuntimeError("connection refused")))
        self.assertNotIn("certificate", wire.exhausted_message(5, RuntimeError("SSL: certificate verify failed")))

    def test_child_environment(self):
        os.environ.update(HERMES_VIBE_ACP_BIN="/x", HERMES_HOME="/y", MISTRAL_API_KEY="k", OTHER_TOKEN="t")
        env = client.child_env()
        self.assertEqual(env.get("HERMES_VIBE_ACP_BIN"), "/x")
        self.assertFalse({"HERMES_HOME", "MISTRAL_API_KEY", "OTHER_TOKEN"} & env.keys())


if __name__ == "__main__":
    unittest.main()
