"""A stand-in for ``vibe-acp``: answers the ACP calls the client makes, driven by the prompt text.

The last user line starting with ``{`` is a JSON object: ``reply`` (text to stream back), ``calls``
(functions to announce and ask permission for, as ``[name, arguments]``), ``mode``, ``hang``, or
``fail_once`` (a marker file: the first attempt streams half an answer, then fails like a dropped
connection). ``show`` streams back the ``session/new`` parameters and the child's settings.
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
signed_in = "--signed-out" not in sys.argv
session, mode, opened = f"session-{os.getpid()}", "accept-edits", {}


def answers_until_cancelled(waiting):
    """Read the replies to permission requests; True when the client cancelled the turn first."""
    cancelled = False
    while waiting:
        answer = json.loads(sys.stdin.readline())
        if answer.get("method") == "session/cancel":
            cancelled = True
        elif answer.get("id") in waiting:
            waiting.discard(answer["id"])
            if answer["result"]["outcome"]["outcome"] != "cancelled":
                say("RAN")
    return cancelled


for line in sys.stdin:
    call = json.loads(line)
    method, params, call_id = call.get("method"), call.get("params") or {}, call.get("id")
    if method == "initialize":
        methods = [] if "--no-browser" in sys.argv else [{"id": "browser-auth-delegated"}]
        send(id=call_id, result={"protocolVersion": 1, "authMethods": methods})
    elif method == "_auth/status":
        send(id=call_id, result={"authenticated": signed_in})
    elif method == "authenticate" and (params.get("_meta") or {}).get("action", "start") == "start":
        send(id=call_id, result={"_meta": {"browser-auth-delegated": {
            "attemptId": "a1", "signInUrl": "https://example.test/sign-in?id=a1"}}})
    elif method == "authenticate" and "--expired" in sys.argv:
        send(id=call_id, error={"code": -32602, "message": "Sign-in expired."})
    elif method == "authenticate" and "--rate-limited" in sys.argv:
        sys.argv.remove("--rate-limited")
        send(id=call_id, error={"code": -32602, "message": "Browser sign-in status could not be retrieved."})
    elif method == "authenticate":
        signed_in = params["_meta"]["attemptId"] == "a1"
        send(id=call_id, result={"_meta": {"browser-auth-delegated": {"attemptId": "a1", "status": "completed"}}})
    elif method == "session/new" and not signed_in:
        send(id=call_id, error={"code": -32000, "message": "Missing API key for mistral provider."})
    elif method == "session/new":
        mode, opened = "accept-edits", params
        send(id=call_id, result={"sessionId": session, "configOptions": modes})
    elif method == "session/set_config_option":
        mode = params["value"]
        send(id=call_id, result={})
    elif method == "session/close":
        send(id=call_id, result={})
    elif method == "session/prompt" and params["sessionId"] != session:
        send(id=call_id, error={"code": -32602, "message": "unknown session"})
    elif method == "session/prompt":
        text = params["prompt"][0]["text"]
        order = json.loads([row for row in text.splitlines() if row.startswith('{"')][-1])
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
        if "show" in order:
            say(json.dumps({"opened": opened, "cwd": os.getcwd(), "files": os.listdir("."), "env": {k: v for k, v in os.environ.items() if k != "LC_CTYPE"}}))
        stop, waiting = "end_turn", set()
        for number, (name, arguments) in enumerate(order.get("calls", [])):
            effect = f"effect-{number}"
            send(method="session/update", params={"update": {
                "sessionUpdate": "tool_call", "toolCallId": effect, "status": "in_progress",
                "rawInput": arguments, "_meta": {"tool_name": name}}})
            send(id=effect, method="session/request_permission", params={
                "toolCall": {"toolCallId": effect}, "options": [{"optionId": "yes", "kind": "allow_once"}]})
            waiting.add(effect)
        if waiting:
            stop = "cancelled" if answers_until_cancelled(waiting) else "end_turn"
            if stop == "end_turn":
                say("declined")
        send(id=call_id, result={"stopReason": stop, "usage": {"inputTokens": 7, "outputTokens": 3, "totalTokens": 10}})
