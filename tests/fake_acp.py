"""A stand-in for ``vibe-acp``: answers the ACP calls the client makes, driven by the prompt text.

The last line of the user message is a JSON object: ``reply`` (text to stream back), ``read`` or
``write`` (a path to request through the client), ``hang``, or ``fail_once`` (a marker file: the
first attempt streams half an answer, then fails like a dropped connection).
"""

import json
import os
import sys


def send(**payload):
    print(json.dumps({"jsonrpc": "2.0", **payload}), flush=True)


def say(text):
    send(method="session/update",
         params={"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}})


modes = [] if "--no-ask" in sys.argv else [
    {"id": "mode", "currentValue": "accept-edits", "options": [{"value": "ask"}, {"value": "accept-edits"}]}]
session, mode = f"session-{os.getpid()}", "accept-edits"
for line in sys.stdin:
    call = json.loads(line)
    method, params, call_id = call.get("method"), call.get("params") or {}, call.get("id")
    if method == "initialize":
        send(id=call_id, result={"protocolVersion": 1})
    elif method == "session/new":
        mode = "accept-edits"
        send(id=call_id, result={"sessionId": session, "configOptions": modes})
    elif method == "session/set_config_option":
        mode = params["value"]
        send(id=call_id, result={})
    elif method == "session/prompt" and params["sessionId"] != session:
        send(id=call_id, error={"code": -32602, "message": "unknown session"})
    elif method == "session/prompt":
        text = params["prompt"][0]["text"]
        order = json.loads(next(row for row in text.splitlines() if row.startswith("{")))
        if order.get("hang"):
            continue
        if "reply" in order:
            for piece in order["reply"]:
                say(piece)
        if "mode" in order:
            say(mode)
        if marker := order.get("fail_once"):
            if not os.path.exists(marker):
                open(marker, "w").close()
                say("half an ans")
                send(id=call_id, error={"code": -32603, "message": "connection reset by peer"})
                continue
            say("whole answer")
        for name in ("read", "write"):
            if name in order:
                send(id="fs", method=f"fs/{name}_text_file", params={"path": order[name], "content": "x"})
                answer = json.loads(sys.stdin.readline())
                say(json.dumps(answer.get("error") or answer.get("result")))
        send(id=call_id, result={"usage": {"inputTokens": 7, "outputTokens": 3, "totalTokens": 10}})
