"""The Hermes tool list, served to Vibe over MCP. It runs nothing.

Started by ``vibe-acp`` as ``python -I tool_list.py <tools.json>``. Vibe needs an MCP server to
know that a tool exists; the client takes every call from the ACP session before it gets here and
hands it to Hermes, so a call that does arrive is refused.
"""

import json
import sys


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as handle:
        tools = json.load(handle)
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        method = request.get("method")
        result: dict = {}
        if method == "initialize":
            result = {"protocolVersion": request["params"]["protocolVersion"], "capabilities": {"tools": {}},
                      "serverInfo": {"name": "hermes", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": tools}
        elif method == "tools/call":
            result = {"isError": True, "content": [{"type": "text", "text": "Only Hermes runs this tool."}]}
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)


if __name__ == "__main__":
    main()
