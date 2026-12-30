"""Control server for the night verification (127.0.0.1:8781), used by the buttons
on the progress page (http://127.0.0.1:8765/n0a) and by N0A_Verify.exe.

  GET  /status  what is running (runner, training process, stop flag, night window)
  POST /start   remove the stop flag and run autorun.ps1 (starts the runner / watcher if
                they are not running; the GPU is still used only from 23:00 to 07:00)
  POST /stop    set the stop flag: the training process saves its state at the next
                step and exits; nothing starts again until /start
Requests must carry the header "X-N0A: 1" (so other web pages cannot press the buttons:
the browser asks first, and only the progress page's origin is allowed).
"""
from __future__ import annotations

import json
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
STOP = RES / "STOP"
AUTORUN = HERE / "autorun.ps1"
LOG = RES / "autorun.log"
ALLOWED = {"http://127.0.0.1:8765", "http://localhost:8765"}
PORT = 8781


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M") + "  " + msg + "\n")


def procs():
    ps = ("Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'bash.exe' -and $_.CommandLine -like '*night_queue2*' "
          "-and $_.CommandLine -notlike '*snapshot*') -or ($_.Name -eq 'python.exe' -and $_.CommandLine -like '*blend_compare*') } "
          "| ForEach-Object { $_.Name }")
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                         timeout=60, creationflags=0x08000000).stdout
    names = out.split()
    return {"runner": "bash.exe" in names, "training": "python.exe" in names}


def status():
    st = {}
    try:
        st = json.loads((RES / "blend_20261210_1648.json").read_text(encoding="utf-8")).get("state", {})
    except Exception:
        pass
    h = time.localtime().tm_hour
    return {**procs(), "stop_flag": STOP.exists(), "in_window": h >= 23 or h < 7, "state": st,
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


class H(BaseHTTPRequestHandler):
    def _cors(self):
        o = self.headers.get("Origin")
        if o in ALLOWED:
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Access-Control-Allow-Headers", "X-N0A")
            self.send_header("Access-Control-Allow-Methods", "GET, POST")

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _ok(self):
        if self.headers.get("X-N0A") != "1":
            self._json(403, {"error": "missing X-N0A header"})
            return False
        o = self.headers.get("Origin")
        if o is not None and o not in ALLOWED:
            self._json(403, {"error": "origin not allowed"})
            return False
        return True

    def do_GET(self):
        if self.path.startswith("/status"):
            if self._ok():
                self._json(200, status())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._ok():
            return
        if self.path.startswith("/start"):
            if STOP.exists():
                STOP.unlink()
            log("start button: stop flag cleared, running autorun")
            subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
                              "-File", str(AUTORUN)], creationflags=0x08000000)
            time.sleep(6)
            s = status()
            msg = ("検証を開始しました。" if s["runner"] else "起動を試みました(数十秒後に状態を確認してください)。") + \
                  ("夜間なので、すぐに学習が始まります。" if s["in_window"] else "GPU を使うのは23時から7時なので、23時に自動で学習が始まります。")
            self._json(200, {**s, "message": msg})
        elif self.path.startswith("/stop"):
            STOP.write_text(time.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")
            log("stop button: stop flag set")
            self._json(200, {**status(), "message": "停止を指示しました。学習中の種類は次のステップで状態を保存して止まります。再開ボタンで続きから再開できます。"})
        else:
            self._json(404, {"error": "not found"})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
