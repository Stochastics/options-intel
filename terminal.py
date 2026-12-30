"""Strike Desk: one local app for the briefing and scanners.

    python3 terminal.py            # http://127.0.0.1:8765

Generated pages live in data/terminal/ (gitignored).
"""

import json
import subprocess
import sys
import threading
import webbrowser
from contextlib import nullcontext
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import terminal_data as td
from cache_utils import latest_cache_dir, load_meta
from terminal_data import OUT, ROOT
from wild import wild
PORT = 8765
WATCHLIST = "watchlist.yaml"

# (label, page, script, extra args)
PAGES = [
    ("Briefing", "briefing.html", "morning_briefing.py", []),
    ("Wheel", "wheel.html", "put_scanner.py", ["-w", WATCHLIST, "--cache"]),
    ("Iron Condors", "condors.html", "condor_scanner.py", ["-w", WATCHLIST, "--cache"]),
    ("Long Calls", "long_calls.html", "long_call_scanner.py", ["-w", WATCHLIST, "--cache"]),
    ("Butterflies", "butterflies.html", "butterfly_scanner.py", ["-w", WATCHLIST, "--cache"]),
    ("Straddles", "straddles.html", "straddle_scanner.py", ["-w", WATCHLIST, "--cache"]),
]

state = {"running": False, "step": "", "errors": []}
lock = threading.Lock()


def steps():
    yield "Market data", ["data_pull.py", "-w", WATCHLIST, "-p", "2y"]
    # The briefing goes last so it reads the freshest cache.
    for label, page, script, args in PAGES[1:] + PAGES[:1]:
        yield label, [script, *args, "-o", str(OUT / page)]


def refresh():
    try:
        for label, command in steps():
            state["step"] = label
            with open(OUT / "refresh.log", "a") as log:
                code = subprocess.run([sys.executable, *command], cwd=ROOT,
                                      stdout=log, stderr=subprocess.STDOUT).returncode
            if code:
                state["errors"].append(label)
                if label == "Market data":
                    break
        if not state["errors"]:
            td.snapshot()
    except Exception as error:
        state["errors"].append(str(error))
    finally:
        state.update(running=False, step="")


def start_refresh():
    with lock:
        if state["running"]:
            return
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "refresh.log").write_text("")
        state.update(running=True, step="Starting", errors=[])
    threading.Thread(target=refresh, daemon=True).start()


def status():
    built = {p: (OUT / p).stat().st_mtime for _, p, _, _ in PAGES if (OUT / p).exists()}
    cache = latest_cache_dir()
    meta = (load_meta(cache) or {}) if cache else {}
    return {**state, "built": built, "pulled_at": meta.get("pulled_at")}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(OUT), **kwargs)

    def log_message(self, *args):
        pass

    def local(self):
        # Rejects other hostnames that resolve to this machine (DNS rebinding).
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def send(self, body, kind="application/json", code=200):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def reply(self, produce):
        try:
            self.send(json.dumps(produce()))
        except Exception as error:
            self.send(json.dumps({"error": str(error)}), code=400)

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        url = urlsplit(self.path)
        if url.path == "/":
            return self.send((ROOT / "terminal_ui.html").read_text(), "text/html; charset=utf-8")
        if url.path in ("/chart_ta.js", "/synth.js"):
            return self.send((ROOT / url.path[1:]).read_text(), "text/javascript; charset=utf-8")
        routes = {
            "/status": status,
            "/api/overview": td.overview,
            "/api/wild": lambda: td.clean(wild(td.watchlist())),
            "/api/watchlist": lambda: {"tickers": td.watchlist_buckets(), "buckets": {k: v[0] for k, v in td.BUCKETS.items()}},
            "/api/ticker": lambda: td.ticker_view(parse_qs(url.query).get("s", [""])[0]),
        }
        if url.path in routes:
            return self.reply(routes[url.path])
        # Only the generated pages are served as files.
        if url.path[1:] in {page for _, page, _, _ in PAGES}:
            return super().do_GET()
        self.send_error(404)

    def do_POST(self):
        # The custom header stops other websites from posting here.
        if not self.local() or self.headers.get("X-Terminal") != "1":
            return self.send_error(403)
        routes = {
            "/refresh": lambda body: start_refresh(),
            "/api/watchlist": lambda body: td.edit_watchlist(
                body["action"], body["ticker"], body.get("bucket", "medium_risk"), body.get("sector", "")),
        }
        if self.path not in routes:
            return self.send_error(404)

        def run():
            size = int(self.headers.get("Content-Length") or 0)
            if size > 10_000:
                raise ValueError("Request too large.")
            with lock if self.path != "/refresh" else nullcontext():
                routes[self.path](json.loads(self.rfile.read(size) or b"{}"))
            return {}

        self.reply(run)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{PORT}/"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"Port {PORT} is in use; the terminal may already be running at {url}")
        webbrowser.open(url)
        return
    if len(status()["built"]) < len(PAGES):
        start_refresh()
    print(f"Strike Desk: {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
