"""A stdio language server fixture with deterministic diagnostics."""

import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse


def send(message):
    body = json.dumps(message).encode()
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    sys.stdout.buffer.flush()


def diagnostics(document):
    # Each "#error text" line is one diagnostic whose message stays the same.
    marked = [
        {
            "range": {"start": {"line": line, "character": 0}, "end": {"line": line, "character": 1}},
            "severity": 1,
            "message": text.removeprefix("#error "),
        }
        for line, text in enumerate(document["text"].splitlines())
        if text.startswith("#error ")
    ]
    if "broken" not in document["text"]:
        return marked
    return marked + [{
        "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
        "severity": 1,
        "message": f"type error in {document['languageId']} version {document['version']}",
    }]


documents = {}
pull = "--pull" in sys.argv
while True:
    length = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            sys.exit(0)
        if line == b"\r\n":
            break
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":", 1)[1])
    message = json.loads(sys.stdin.buffer.read(length))
    method = message.get("method")
    params = message.get("params", {})
    result = None
    if method == "initialize":
        result = {"capabilities": {"diagnosticProvider": {}} if pull else {}}
    elif method in ("textDocument/didOpen", "textDocument/didChange"):
        document = params["textDocument"]
        uri = document["uri"]
        if method == "textDocument/didOpen":
            documents[uri] = document
        else:
            documents[uri].update(document)
            documents[uri]["text"] = params["contentChanges"][0]["text"]
        if not pull:
            send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {
                "uri": uri, "version": documents[uri]["version"], "diagnostics": diagnostics(documents[uri]),
            }})
    elif method == "textDocument/diagnostic":
        result = {"kind": "full", "items": diagnostics(documents[params["textDocument"]["uri"]])}
    elif method == "textDocument/hover":
        result = {"contents": {"kind": "plaintext", "value": documents[params["textDocument"]["uri"]]["languageId"]}}
    elif method == "textDocument/rename":
        # Renames the word at the position in each file beside this one.
        path = Path(unquote(urlparse(params["textDocument"]["uri"]).path))
        position = params["position"]
        # An open document wins over the disk, as in real servers.
        def current(file):
            opened = documents.get(file.as_uri())
            return opened["text"] if opened else file.read_text()

        line = current(path).splitlines()[position["line"]]
        word = re.match(r"\w+", line[position["character"]:]).group()
        result = {"changes": {}}
        for other in sorted(path.parent.glob("*.py")):
            edits = [
                {"range": {"start": {"line": number, "character": found.start()},
                           "end": {"line": number, "character": found.end()}},
                 "newText": params["newName"]}
                for number, text in enumerate(current(other).splitlines())
                for found in re.finditer(rf"\b{word}\b", text)
            ]
            if edits:
                result["changes"][other.as_uri()] = edits
    elif method == "exit":
        sys.exit(0)
    if "id" in message:
        send({"jsonrpc": "2.0", "id": message["id"], "result": result})
