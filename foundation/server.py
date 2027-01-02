"""Small, single-device, loopback-only chat-completions server for MoteEval and local use."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import time
import uuid

from .runtime import Engine, WEIGHTS


def messages_for_chat(raw):
    if not isinstance(raw, list) or not 1 <= len(raw) <= 128:
        raise ValueError("Expected 1..128 messages")
    for item in raw:
        if not isinstance(item, dict) or set(item) != {"role","content"} or not isinstance(item["content"],str):
            raise ValueError("Expected role/content string messages")
        item["content"].encode("utf-8")
    if raw[0]["role"] == "system":
        if len(raw)<2 or raw[1]["role"] != "user":
            raise ValueError("System message requires a user message")
        # No trained system ID. Match the baseline's system + blank line + question.
        return [{"role":"user","content":raw[0]["content"]+"\n\n"+raw[1]["content"]}, *raw[2:]]
    return raw


class LocalServer(HTTPServer):
    def __init__(self, bundle, device, port=0, *, cuda_graph=False):
        self.engine = Engine(bundle,device,cuda_graph=cuda_graph)
        m = self.engine.manifest
        self.model_id = f"motegpt-{m['profile']}-{m['files'][WEIGHTS][:16]}"
        super().__init__(("127.0.0.1",port),Handler)


class Handler(BaseHTTPRequestHandler):
    timeout = 15
    server_version = "MoteGPT"
    sys_version = ""

    def log_message(self, *_):
        # Do not log prompts or client-supplied headers.
        return

    def send_json(self, status, value):
        raw = json.dumps(value,ensure_ascii=False,allow_nan=False).encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(raw)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(raw)

    def approved(self):
        port = self.server.server_port
        if (self.headers.get("Host") not in {f"127.0.0.1:{port}",f"localhost:{port}"}
                or self.headers.get("Origin") is not None):
            self.send_json(403,{"error":"Loopback API clients only"})
            return False
        return True

    def do_GET(self):
        if not self.approved():
            return
        if self.path != "/v1/models":
            return self.send_json(404,{"error":"Unknown endpoint"})
        self.send_json(200,{"object":"list","data":[{"id":self.server.model_id,
                       "object":"model","owned_by":"local"}]})

    def stream_error(self):
        self.close_connection = True
        try:
            self.wfile.write(b'event: error\ndata: {"error":{"message":"Local inference failure"}}\n\n')
        except OSError:
            return

    def do_POST(self):
        if not self.approved():
            return
        if self.path != "/v1/chat/completions":
            return self.send_json(404,{"error":"Unknown endpoint"})
        sent = False
        try:
            if (self.headers.get_content_type() != "application/json" or "Transfer-Encoding" in self.headers
                    or len(self.headers.get_all("Content-Length",[])) != 1):
                raise ValueError("Use JSON with Content-Length")
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 256*1024:
                raise ValueError("Body too large")
            data = json.loads(self.rfile.read(size).decode("utf8"))
            if not isinstance(data,dict) or set(data)-{"model","messages","max_tokens","temperature","stream"}:
                raise ValueError("Unsupported request fields")
            if data.get("model") != self.server.model_id:
                raise ValueError("Choose the local model from /v1/models")
            if type(data.get("temperature",0)) not in (int,float) or data.get("temperature",0)!=0:
                raise ValueError("Only greedy decoding with temperature 0 is supported")
            streaming = data.get("stream",False)
            limit = data.get("max_tokens",48)
            if type(streaming) is not bool or type(limit) is not int or not 1<=limit<=1024:
                raise ValueError("Invalid stream/max_tokens")
            history = messages_for_chat(data.get("messages"))
            engine = self.server.engine
            ids, _ = engine.codec.conversation(history,prompt=True)
            if len(ids)+limit > engine.context:
                raise ValueError("Prompt and output budget exceed context")
            meta = {"model":self.server.model_id, "created":int(time.time()),"id":"chatcmpl-"+uuid.uuid4().hex}

            def send_chunk(delta, reason=None):
                item = {**meta, "object":"chat.completion.chunk",
                        "choices":[{"index":0,"delta":delta,"finish_reason":reason}]}
                self.wfile.write(("data: "+json.dumps(item,ensure_ascii=False)+"\n\n").encode("utf8"))

            if streaming:
                self.send_response(200)
                self.send_header("Content-Type","text/event-stream; charset=utf-8")
                self.send_header("Cache-Control","no-store")
                self.end_headers()
                sent = True
                send_chunk({"role":"assistant"})
            reply = engine.generate_ids(ids,limit,emit=(lambda s:send_chunk({"content":s})) if streaming else None)
            reason = "length" if reply.finish=="length" else "stop"
            if streaming:
                send_chunk({},reason)
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                completion = reply.generated_tokens + int(reply.finish in ("control","eos"))
                self.send_json(200,{**meta,"object":"chat.completion",
                    "choices":[{"index":0,"finish_reason":reason,
                                "message":{"role":"assistant","content":reply.content}}],
                    "usage":{"prompt_tokens":len(ids),"completion_tokens":completion,
                             "total_tokens":len(ids)+completion}})
        except (BrokenPipeError,ConnectionResetError,TimeoutError):
            return
        except (ValueError,TypeError,KeyError,RecursionError):
            if sent:
                self.stream_error()
            else:
                self.send_json(400,{"error":"Invalid request. Check model, message roles, context and decoding options."})
        except (RuntimeError,FloatingPointError):
            if sent:
                self.stream_error()
            else:
                self.send_json(500,{"error":"Local inference failure"})


def serve(bundle, device, port, cuda_graph=False):
    with LocalServer(bundle, device, port, cuda_graph=cuda_graph) as server:
        print(f"Local API http://127.0.0.1:{server.server_port}/v1 · {server.model_id}",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
