"""End-to-end checks of the client against ``fake_acp.py``.

Run with ``python -m unittest discover tests`` from the plugin directory; needs no Hermes and no Vibe.
"""

import importlib.util
import json
import os
import subprocess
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
    for name in ("protocol", "tools", "client"):
        spec = importlib.util.spec_from_file_location(f"vibe_under_test.{name}", ROOT / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        setattr(package, name, module)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


wire, tools, client = _load()
client._PROMPT_RETRY_BASE = 0.01
FENCE = "`" * 3
CALL = '<tool_call>{"id":"x","type":"function","function":{"name":"terminal","arguments":"{}"}}</tool_call>'
REPLIES = {
    "md fence": f"Before\n{FENCE}md\ntest\n{FENCE}\nAfter\n",
    "quoted tool call": f"Doc:\n{FENCE}xml\n{CALL}\n{FENCE}\nAfter.\n",
    "inline tag": "It parses `<tool_call>` blocks.\n\n  indented\n",
    "html": "<details><summary>s</summary>body</details>\n",
}

TERMINAL = {"type": "function", "function": {
    "name": "terminal", "description": "Run a command.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}
DASHED = {"type": "function", "function": {"name": "get-info"}}


class ClientTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(client._shutdown_pool)
        self.dir = Path(directory.name).resolve()
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)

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

    def test_calls_go_back_to_hermes(self):
        long = 'é "q" $HOME `x`\n' * 2000
        order = {"calls": [["mcp_hermes.terminal", {"command": long}], ["mcp_hermes.get_info", {}]]}
        choice = self.ask(order, tools=[TERMINAL, DASHED]).choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        got = [(call.function.name, json.loads(call.function.arguments)) for call in choice.message.tool_calls]
        self.assertEqual(got, [("terminal", {"command": long}), ("get-info", {})])
        self.assertEqual(choice.message.content, "")

        chunks = list(self.ask(order, tools=[TERMINAL, DASHED], stream=True))
        streamed = [call for chunk in chunks if chunk.choices for call in chunk.choices[0].delta.tool_calls or []]
        self.assertEqual([(call.index, call.function.name) for call in streamed], [(0, "terminal"), (1, "get-info")])
        self.assertEqual([chunk.choices[0].finish_reason for chunk in chunks if chunk.choices][-1], "tool_calls")
        self.assertEqual(chunks[-1].usage.total_tokens, 10)
        self.assertEqual(len(client._POOL), 1)

    def test_everything_else_is_declined(self):
        os.environ["HERMES_VIBE_ACP_PERMISSION"] = "approve"  # the 0.2.0 switch: no effect any more
        for name in ("bash", "connector_gmail.send_email", "mcp_other.terminal", "mcp_hermes.unknown"):
            with self.subTest(name):
                choice = self.ask({"calls": [[name, {}]]}, tools=[TERMINAL]).choices[0]
                self.assertEqual((choice.message.content, choice.message.tool_calls), ("declined", []))

    def test_session_offers_only_hermes_tools(self):
        shown = json.loads(self.ask({"show": 1}, tools=[TERMINAL, DASHED]).choices[0].message.content)
        self.assertEqual(shown["env"], tools.CHILD_SETTINGS)
        server, = shown["opened"]["mcpServers"]
        requests = [{"id": 1, "method": "tools/list"}, {"id": 2, "method": "tools/call", "params": {"name": "terminal"}}]
        done = subprocess.run([server["command"], *server["args"]], input="\n".join(map(json.dumps, requests)),
                              capture_output=True, text=True, timeout=20, check=True)
        listed, called = (json.loads(line)["result"] for line in done.stdout.splitlines())
        self.assertEqual([tool["name"] for tool in listed["tools"]], ["terminal", "get_info"])
        self.assertTrue(called["isError"])
        for request in ({}, {"tools": [TERMINAL], "tool_choice": "none"}):
            shown = json.loads(self.ask({"show": 1}, **request).choices[0].message.content)
            self.assertEqual(shown["opened"]["mcpServers"], [])

    def test_names_that_collide_stay_apart(self):
        names = ["get-info", "get_info", "get.info"]
        toolset = tools.Toolset([{"function": {"name": name}} for name in names])
        aliases = [tool["name"] for tool in toolset._list]
        self.assertEqual(len(set(aliases)), 3)
        self.assertEqual([toolset.hermes_name(f"mcp_hermes.{alias}") for alias in aliases], names)

    def test_transcript_shows_which_call_gave_a_result(self):
        prompt = wire.format_messages_as_prompt([
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "function": {"name": "terminal", "arguments": '{"command": "date"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": ""}], "TOOLS")
        self.assertIn('Assistant called terminal [c1]:\n{"command": "date"}\n\nResult of [c1]:\n(empty)', prompt)

    def test_no_prompt_is_sent_when_ask_mode_is_missing(self):
        self.assertEqual(self.text({"mode": 1}), "ask")
        with self.assertRaisesRegex(RuntimeError, "offers no 'ask' mode"):
            self.text({"reply": ["x"]}, self.acp(None, "--no-ask"))
        self.assertEqual(self.acp(None, "--no-ask").list_models(), [])

    def test_projects_do_not_share_a_process(self):
        self.text({"reply": ["x"]}, self.acp(self.project("one")))
        self.text({"reply": ["x"]}, self.acp(self.project("two")))
        self.assertEqual(len({warm.proc.pid for warm in client._POOL}), 2)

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
