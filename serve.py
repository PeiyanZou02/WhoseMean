"""Whose Mean? local server: the web studio, plus live Stable Diffusion means when the model is available.

    python serve.py [--port 8787] [--no-sd]
"""
import argparse, json, threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SD = {"state": "off", "model": None}
LOCK = threading.Lock()


def load_sd():
    SD["state"] = "loading"
    try:
        from tools.sd_means import SDMean
        SD.update(model=SDMean(json.loads((ROOT / "web/data/works.json").read_text(encoding="utf-8"))), state="ready")
    except Exception as error:
        SD["state"] = "off"
        print(f"Stable Diffusion is off, stored pictures are used instead ({type(error).__name__}: {error})", flush=True)


class Handler(SimpleHTTPRequestHandler):
    # Windows can map .js to text/plain in the registry, which browsers refuse for modules
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".mjs": "text/javascript", ".webp": "image/webp", ".otf": "font/otf"}

    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT / "web"), **k)

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def reply(self, code, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/sd":
            return self.reply(200, {"state": SD["state"]})
        super().do_GET()

    def do_POST(self):
        origin = self.headers.get("Origin", "")
        if self.path != "/sd" or (origin and origin.split("//")[-1] != self.headers.get("Host")):
            return self.reply(403, {"error": "Not allowed"})
        if SD["state"] != "ready":
            return self.reply(503, {"error": "Stable Diffusion is not running"})
        try:
            q = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 100_000)))
            ids = sorted({int(i) for i in q["works"] if 0 <= int(i) < len(SD["model"].works)})
            if not ids:
                raise ValueError("No works selected")
            with LOCK:
                image = SD["model"].webp(ids, int(q.get("seed", 0)), "picture" if q.get("source") == "picture" else "text")
        except (KeyError, ValueError, TypeError) as error:
            return self.reply(400, {"error": str(error)})
        self.reply(200, image, "image/webp")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--port", type=int, default=8787)
    args.add_argument("--no-sd", action="store_true")
    args = args.parse_args()
    if not args.no_sd:
        threading.Thread(target=load_sd, daemon=True).start()
    print(f"Whose Mean?  http://localhost:{args.port}", flush=True)
    ThreadingHTTPServer.request_queue_size = 128  # the page opens many files at once; the default of 5 refuses some
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
