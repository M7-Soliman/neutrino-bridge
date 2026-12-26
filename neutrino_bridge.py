#!/usr/bin/env python3
"""Anthropic Messages API -> OpenAI chat completions bridge, for Claude Code on a local model.

Standard library only. Listens on 127.0.0.1 and talks only to UPSTREAM.
Not supported: images, prompt caching, server-side tools such as web search.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("BRIDGE_UPSTREAM", "http://127.0.0.1:8000/v1")
PORT = int(os.environ.get("BRIDGE_PORT", "8010"))
MODEL = os.environ.get("BRIDGE_MODEL", "neutrino-2")
EFFORT = os.environ.get("BRIDGE_EFFORT", "low")
MAX_OUT = int(os.environ.get("BRIDGE_MAX_TOKENS", "8192"))
STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}


def text_of(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out = []
    for b in content:
        if b.get("type") == "text":
            out.append(b["text"])
        elif b.get("type") in ("image", "document"):
            out.append(f"[{b['type']} omitted: this local model is text-only]")
    return "\n".join(out)


def to_openai(req):
    msgs = []
    if req.get("system"):
        msgs.append({"role": "system", "content": text_of(req["system"])})
    for m in req["messages"]:
        content = m["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if m["role"] == "assistant":
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                     for b in content if b.get("type") == "tool_use"]
            msg = {"role": "assistant", "content": text_of(content)}
            if calls:
                msg["tool_calls"] = calls
            msgs.append(msg)
            continue
        for b in content:  # tool results must directly follow the call
            if b.get("type") == "tool_result":
                t = text_of(b.get("content"))
                msgs.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                             "content": ("Error: " + t) if b.get("is_error") else t})
        t = text_of(content)
        if t:
            msgs.append({"role": "user", "content": t})
    out = {"model": MODEL, "messages": msgs, "stream": True,
           "stream_options": {"include_usage": True}, "reasoning_effort": EFFORT,
           "max_tokens": min(req.get("max_tokens") or MAX_OUT, MAX_OUT)}
    for k in ("temperature", "top_p"):
        if k in req:
            out[k] = req[k]
    if req.get("stop_sequences"):
        out["stop"] = req["stop_sequences"]
    tools = [{"type": "function", "function": {
        "name": t["name"], "description": t.get("description", ""),
        "parameters": t["input_schema"]}} for t in req.get("tools", []) if "input_schema" in t]
    if tools:
        out["tools"] = tools
        choice = req.get("tool_choice") or {}
        if choice.get("type") == "tool":
            out["tool_choice"] = {"type": "function", "function": {"name": choice["name"]}}
        elif choice.get("type") in ("any", "none"):
            out["tool_choice"] = {"any": "required", "none": "none"}[choice["type"]]
    return out


def events(upstream, model, est):
    """Yield Anthropic stream events from an OpenAI SSE stream."""
    yield {"type": "message_start", "message": {
        "id": "msg_" + uuid.uuid4().hex, "type": "message", "role": "assistant", "model": model,
        "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": est, "output_tokens": 0}}}
    idx, kind, tool_key, finish, usage, used_tool = -1, None, None, None, {}, False
    for raw in upstream:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        if chunk.get("error"):
            yield {"type": "error", "error": {"type": "api_error", "message": str(chunk["error"])}}
            return
        usage = chunk.get("usage") or usage
        for ch in chunk.get("choices", []):
            finish = ch.get("finish_reason") or finish
            d = ch.get("delta") or {}
            if d.get("content"):
                if kind != "text":
                    if kind:
                        yield {"type": "content_block_stop", "index": idx}
                    idx, kind = idx + 1, "text"
                    yield {"type": "content_block_start", "index": idx,
                           "content_block": {"type": "text", "text": ""}}
                yield {"type": "content_block_delta", "index": idx,
                       "delta": {"type": "text_delta", "text": d["content"]}}
            for tc in d.get("tool_calls") or []:
                fn = tc.get("function") or {}
                key = tc.get("index", 0)
                if kind != "tool" or key != tool_key:
                    if kind:
                        yield {"type": "content_block_stop", "index": idx}
                    idx, kind, tool_key, used_tool = idx + 1, "tool", key, True
                    yield {"type": "content_block_start", "index": idx, "content_block": {
                        "type": "tool_use", "id": tc.get("id") or "toolu_" + uuid.uuid4().hex,
                        "name": fn.get("name", ""), "input": {}}}
                if fn.get("arguments"):
                    yield {"type": "content_block_delta", "index": idx, "delta": {
                        "type": "input_json_delta", "partial_json": fn["arguments"]}}
    if kind:
        yield {"type": "content_block_stop", "index": idx}
    reason = "tool_use" if used_tool and finish != "length" else STOP.get(finish, "end_turn")
    yield {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
           "usage": {"input_tokens": usage.get("prompt_tokens", est),
                     "output_tokens": usage.get("completion_tokens", 0)}}
    yield {"type": "message_stop"}


def collect(evs):
    """Fold stream events into one non-streaming response."""
    msg, parts = None, []
    for e in evs:
        t = e["type"]
        if t == "message_start":
            msg = e["message"]
        elif t == "content_block_start":
            msg["content"].append(e["content_block"])
            parts.append("")
        elif t == "content_block_delta":
            parts[-1] += e["delta"].get("text", e["delta"].get("partial_json", ""))
        elif t == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["usage"] = e["usage"]
        elif t == "error":
            raise RuntimeError(e["error"]["message"])
    for block, s in zip(msg["content"], parts):
        if block["type"] == "text":
            block["text"] = s
        else:
            block["input"] = json.loads(s or "{}")
    return msg


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def fail(self, code, message):
        self.reply(code, {"type": "error", "error": {"type": "api_error", "message": message}})

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        self.reply(200, {"data": [{"type": "model", "id": MODEL, "display_name": MODEL}],
                         "has_more": False})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        path = self.path.split("?")[0]
        est = len(json.dumps([req.get(k) for k in ("system", "messages", "tools")])) // 4
        if path == "/v1/messages/count_tokens":  # estimate: about 4 characters per token
            return self.reply(200, {"input_tokens": est})
        if path != "/v1/messages":
            return self.fail(404, "not supported by this bridge: " + path)
        t0 = time.time()
        started = False
        try:
            up = urllib.request.urlopen(urllib.request.Request(
                UPSTREAM + "/chat/completions", json.dumps(to_openai(req)).encode(),
                {"Content-Type": "application/json"}), timeout=900)
            with up:
                evs = events(up, req.get("model", MODEL), est)
                if not req.get("stream"):
                    return self.reply(200, collect(evs))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                started = True
                for e in evs:
                    self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())
                    self.wfile.flush()
                    if e["type"] == "message_delta":
                        u = e["usage"]
                        print(f"[bridge] in={u['input_tokens']} out={u['output_tokens']} "
                              f"{e['delta']['stop_reason']} {time.time() - t0:.1f}s",
                              file=sys.stderr, flush=True)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            print(f"[bridge] upstream {e.code}: {detail[:500]}", file=sys.stderr, flush=True)
            self.fail(e.code, detail)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Claude Code cancelled the request
        except Exception as e:
            print(f"[bridge] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            if not started:
                self.fail(502, f"{type(e).__name__}: {e}")
        finally:
            self.close_connection = True


if __name__ == "__main__":
    print(f"[bridge] http://127.0.0.1:{PORT} -> {UPSTREAM} ({MODEL})", file=sys.stderr, flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
