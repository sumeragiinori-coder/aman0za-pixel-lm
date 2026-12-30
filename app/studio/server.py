"""N0A Studio: local runtime + chat UI, the twin of AmaN0zA SYSTEM (PixelLM models).

  * Serves the chat UI on http://127.0.0.1:8780
  * OpenAI-compatible API:  GET /v1/models, POST /v1/chat/completions (stream ok)
  * Studio API: /api/models, /api/load, /api/status, /api/chats[/<id>]
Standard library only (plus torch / numpy for the model).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # aman0za/app
from paths import MODELS, USERDATA  # noqa: E402
from pixellm import codec  # noqa: E402
from pixellm.model import PixelLM  # noqa: E402
from experiments.spec_decode import DraftHeads, spec_stream  # noqa: E402

# N0A Studio and AmaN0zA SYSTEM are a twin pair: models built by this
# project (arch aman0za-pixellm-v1) live in models/ and are shown as
# "AmaN0zA SYSTEM". Other Pixel-family models are installed by putting their
# folder (with config.json) in models/_others/ and are listed separately.
OTHERS = MODELS / "_others"
OTHERS.mkdir(parents=True, exist_ok=True)
SYSTEM_NAME = "AmaN0zA SYSTEM"
SYSTEM_ARCH = "aman0za-pixellm-v1"
# arch -> loader(path, device, dtype). Add an entry here to run another Pixel family.
LOADERS = {SYSTEM_ARCH: lambda path, device, dtype: PixelLM.load(path, device=device, dtype=dtype)}

CHATS = USERDATA / "chats"
STATIC = Path(__file__).resolve().parent / "static"
SETTINGS = USERDATA / "settings.json"
CHATS.mkdir(parents=True, exist_ok=True)

DEFAULT_SETTINGS = {"model": None, "temperature": 0.8, "top_k": 40,
                    "top_p": 0.95, "max_new_pixels": 512, "system": "",
                    # idea 176: draft heads (models/<name>/draft.pt) + one-pass check; same output
                    # distribution as plain generation, fewer forward passes when drafts are right
                    "speculative": False}
DRAFT_FILE = "draft.pt"


class Engine:
    def __init__(self):
        self.model = None
        self.name = None
        self.heads = None                  # draft heads of the loaded model, if it has draft.pt
        self.last_spec = None              # stats of the last speculative generation
        self.lock = threading.Lock()       # one generation at a time on the GPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _scan(root, prefix, group):
        out = []
        for d in sorted(root.iterdir() if root.exists() else []):
            if not (d.is_dir() and (d / "config.json").exists()):
                continue
            try:
                cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
                card = d / "card.json"
                card = json.loads(card.read_text(encoding="utf-8")) if card.exists() else {}
            except (OSError, ValueError):
                continue
            arch = cfg.get("arch", "")
            if group == SYSTEM_NAME and arch != SYSTEM_ARCH:
                continue           # stray folder in models/: not part of the system
            weights = d / "model.pt"
            out.append({"name": prefix + d.name, "group": group, "arch": arch,
                        "runnable": arch in LOADERS and weights.exists(),
                        "draft": (d / DRAFT_FILE).exists(),
                        "config": cfg, "card": card, "path": str(d),
                        "size_mb": round(weights.stat().st_size / 2**20, 1) if weights.exists() else 0})
        return out

    @classmethod
    def available(cls):
        return cls._scan(MODELS, "", SYSTEM_NAME) + cls._scan(OTHERS, "_others/", "その他の Pixel モデル")

    def load(self, name):
        found = {m["name"]: m for m in self.available()}
        if name not in found:
            raise ValueError(f"model not found: {name}")
        m = found[name]
        if not m["runnable"]:
            raise ValueError(f"no loader for arch '{m['arch']}' (add one to LOADERS)")
        with self.lock:
            self.model, self.heads = None, None
            torch.cuda.empty_cache() if self.device == "cuda" else None
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            self.model = LOADERS[m["arch"]](Path(m["path"]), self.device, dtype)
            self.name = name
            self.heads = self._load_heads(Path(m["path"]))

    def _load_heads(self, folder):
        """draft.pt next to model.pt, if it fits the model (else plain generation)."""
        f = folder / DRAFT_FILE
        if not f.exists():
            return None
        try:
            heads = DraftHeads.load(f, device=self.device)
        except Exception as e:  # noqa: BLE001
            print(f"draft heads not loaded ({f}): {e}", flush=True)
            return None
        if heads.d != self.model.cfg.d_model:
            print(f"draft heads not loaded ({f}): width {heads.d} != model {self.model.cfg.d_model}", flush=True)
            return None
        return heads

    def stream(self, messages, temperature, top_k, top_p, max_new_pixels, speculative=False):
        if self.model is None:
            raise ValueError("no model loaded")
        msgs = [m for m in messages if m.get("role") in codec.ROLE_PIXELS and m.get("content")]
        px, _ = codec.format_chat(msgs, add_generation_prompt=True)
        dec = codec.StreamDecoder()
        with self.lock:
            if speculative and self.heads is not None:
                st = {}
                self.last_spec = st
                gen = spec_stream(self.model, self.heads, px, max_new_pixels=max_new_pixels,
                                  temperature=temperature, top_k=top_k, top_p=top_p, stats=st)
            else:
                self.last_spec = None
                gen = self.model.stream(px, max_new_pixels=max_new_pixels,
                                        temperature=temperature, top_k=top_k, top_p=top_p)
            for p in gen:
                s = dec.push(p)
                if s:
                    yield s
        tail = dec.flush()
        if tail:
            yield tail


ENGINE = Engine()


def load_settings():
    s = dict(DEFAULT_SETTINGS)
    if SETTINGS.exists():
        s.update(json.loads(SETTINGS.read_text(encoding="utf-8")))
    return s


def save_settings(s):
    SETTINGS.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")


CHAT_ID = re.compile(r"^[a-f0-9]{32}$")


def clean_messages(msgs):
    out = []
    for m in msgs if isinstance(msgs, list) else []:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system"):
            continue
        item = {"role": m["role"], "content": str(m.get("content", ""))}
        st = m.get("stats")
        if isinstance(st, dict):
            try:
                item["stats"] = {"chars": int(st.get("chars", 0)),
                                 "seconds": float(st.get("seconds", 0))}
                for k in ("steps", "kept", "drafted"):   # speculative generation, when used
                    if k in st:
                        item["stats"][k] = int(st[k])
            except (TypeError, ValueError):
                pass
        out.append(item)
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "N0AStudio/1.0"

    def log_message(self, fmt, *a):  # quiet
        pass

    # ---------------------------------------------------------- helpers
    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

    def _sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
        self.wfile.flush()

    def _static(self, rel):
        p = (STATIC / rel).resolve()
        if STATIC.resolve() not in p.parents or not p.is_file():
            return self._json({"error": "not found"}, 404)
        ctype = {".html": "text/html", ".js": "application/javascript",
                 ".css": "text/css", ".svg": "image/svg+xml"}.get(p.suffix, "application/octet-stream")
        data = p.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # ---------------------------------------------------------- security
    def _host_ok(self):
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _write_ok(self):
        """POST/DELETE: same-origin browser requests or non-browser clients only."""
        if not self._host_ok():
            return False
        origin = self.headers.get("Origin")
        if origin is not None:
            port = self.server.server_address[1]
            if origin not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}:
                return False
        if self.command == "POST":
            return self.headers.get("Content-Type", "").split(";")[0].strip() == "application/json"
        return True

    # ---------------------------------------------------------- routes
    def do_GET(self):
        if not self._host_ok():
            return self._json({"error": "forbidden host"}, 403)
        path = self.path.split("?")[0]
        if path == "/":
            return self._static("index.html")
        if path.startswith("/static/"):
            return self._static(path[len("/static/"):])
        if path == "/api/status":
            return self._json({"loaded": ENGINE.name, "device": ENGINE.device,
                               "draft": ENGINE.heads is not None, "settings": load_settings()})
        if path == "/api/models":
            return self._json({"models": [{k: v for k, v in m.items() if k != "path"}
                                          for m in ENGINE.available()],
                               "system": SYSTEM_NAME, "loaded": ENGINE.name})
        if path == "/v1/models":
            return self._json({"object": "list", "data": [
                {"id": m["name"], "object": "model",
                 "owned_by": "aman0za" if m["group"] == SYSTEM_NAME else "pixel-family"}
                for m in ENGINE.available() if m["runnable"]]})
        if path == "/api/chats":
            items = []
            for f in CHATS.glob("*.json"):
                c = json.loads(f.read_text(encoding="utf-8"))
                items.append({"id": c["id"], "title": c.get("title", ""),
                              "updated": c.get("updated", 0)})
            items.sort(key=lambda c: c["updated"], reverse=True)
            return self._json({"chats": items})
        m = re.match(r"^/api/chats/(\w+)$", path)
        if m and CHAT_ID.match(m.group(1)):
            f = CHATS / f"{m.group(1)}.json"
            return self._json(json.loads(f.read_text(encoding="utf-8"))) if f.exists() \
                else self._json({"error": "not found"}, 404)
        return self._json({"error": "not found"}, 404)

    def do_DELETE(self):
        if not self._write_ok():
            return self._json({"error": "forbidden"}, 403)
        m = re.match(r"^/api/chats/(\w+)$", self.path)
        if m and CHAT_ID.match(m.group(1)):
            (CHATS / f"{m.group(1)}.json").unlink(missing_ok=True)
            return self._json({"ok": True})
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._write_ok():
            return self._json({"error": "forbidden"}, 403)
        path = self.path.split("?")[0]
        try:
            body = self._body()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._json({"error": "bad json (UTF-8 JSON expected)"}, 400)

        if path == "/api/load":
            try:
                ENGINE.load(body["name"])
            except Exception as e:  # noqa: BLE001
                return self._json({"error": str(e)}, 400)
            s = load_settings()
            s["model"] = ENGINE.name
            save_settings(s)
            return self._json({"loaded": ENGINE.name})

        if path == "/api/settings":
            s = load_settings()
            s.update({k: v for k, v in body.items() if k in DEFAULT_SETTINGS and k != "model"})
            save_settings(s)
            return self._json(s)

        if path == "/api/chats":
            cid = body.get("id") if CHAT_ID.match(body.get("id") or "") else uuid.uuid4().hex
            chat = {"id": cid, "title": str(body.get("title") or "新しいチャット")[:200],
                    "messages": clean_messages(body.get("messages")), "updated": time.time()}
            (CHATS / f"{cid}.json").write_text(json.dumps(chat, ensure_ascii=False), encoding="utf-8")
            return self._json(chat)

        if path == "/v1/chat/completions":
            return self._chat(body)
        return self._json({"error": "not found"}, 404)

    def _chat(self, body):
        s = load_settings()
        want = body.get("model")
        if want and want != ENGINE.name and any(m["name"] == want for m in ENGINE.available()):
            ENGINE.load(want)
        if ENGINE.model is None:
            return self._json({"error": {"message": "モデルが読み込まれていません"}}, 400)
        params = dict(
            temperature=float(body.get("temperature", s["temperature"])),
            top_k=int(body.get("top_k", s["top_k"])),
            top_p=float(body.get("top_p", s["top_p"])),
            # OpenAI max_tokens is interpreted as pixels (~1 Japanese char each)
            max_new_pixels=int(body.get("max_tokens", s["max_new_pixels"])),
            speculative=bool(body.get("n0a_speculative", s.get("speculative", False))),
        )
        messages = body.get("messages", [])
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        base = {"id": cid, "created": created, "model": ENGINE.name}

        if not body.get("stream"):
            text = "".join(ENGINE.stream(messages, **params))
            out = {**base, "object": "chat.completion", "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": text}}]}
            if ENGINE.last_spec is not None:
                out["n0a_spec"] = dict(ENGINE.last_spec)
            return self._json(out)

        self._sse_start()
        try:
            t0, n = time.time(), 0
            for piece in ENGINE.stream(messages, **params):
                n += len(piece)
                self._sse({**base, "object": "chat.completion.chunk", "choices": [{
                    "index": 0, "delta": {"content": piece}, "finish_reason": None}]})
            stats = {"chars": n, "seconds": round(time.time() - t0, 2)}
            if ENGINE.last_spec is not None:   # forward passes after the prompt, drafts kept / made
                stats.update({k: int(ENGINE.last_spec.get(k, 0)) for k in ("steps", "kept", "drafted")})
            self._sse({**base, "object": "chat.completion.chunk",
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                       "n0a_stats": stats})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # client pressed stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    args = ap.parse_args()
    s = load_settings()
    if s.get("model"):
        try:
            ENGINE.load(s["model"])
        except Exception as e:  # noqa: BLE001
            print("auto-load failed:", e)
    print(f"N0A Studio  http://{args.host}:{args.port}  (model: {ENGINE.name})", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
