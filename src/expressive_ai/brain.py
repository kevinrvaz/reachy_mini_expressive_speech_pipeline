"""Optional, read-only MINERVA Brain telemetry for one assistant process.

Workers update small, bounded records. Serialization and client writes run
outside the audio, model and motion workers, with one latest frame per stream.
"""

import json
import logging
import math
import os
import secrets
import threading
import time
import webbrowser
from collections import deque
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

LOG = logging.getLogger(__name__)
_current = None
_local = threading.local()
_ids = count(1)


def enabled():
    return _current is not None


def audio_enabled():
    feed = _current
    return feed is not None and feed.config.get("mic") != "typed"


def turn_id():
    return getattr(_local, "turn", 0) if enabled() else 0


def set_turn(value):
    _local.turn = value


def new_turn():
    return next(_ids) if enabled() else 0


def _text(value):
    return str(value)[:4096]


class Feed:
    """One writer publishes immutable snapshots. Slow readers skip frames."""

    def __init__(self, config):
        self.session = secrets.token_hex(12)
        self.origin = time.monotonic()
        self.config = config
        self.lock = threading.Lock()
        self.phase = "loading"
        self.turn = {}
        self.recent = deque(maxlen=3)
        self.accepted_metrics = {}
        self.sensors = {}
        self.metrics = {}
        self.active = {}
        self.history = deque(maxlen=32)
        self.background = {}
        self.seq = 0
        self.changed = threading.Event()
        self.changed.set()
        self.condition = threading.Condition()
        self.frame = None
        self.closed = False

    def now(self):
        return round(1000 * (time.monotonic() - self.origin), 3)

    def snapshot(self):
        with self.lock:
            self.seq += 1
            return {
                "version": 1,
                "session": self.session,
                "seq": self.seq,
                "timeMs": self.now(),
                "phase": self.phase,
                "config": self.config.copy(),
                "turn": self.turn.copy(),
                "metrics": self.accepted_metrics.copy(),
                "sensors": self.sensors.copy(),
                "recent": list(self.recent),
                "operations": [
                    *self.history,
                    *self.background.values(),
                    *self.active.values(),
                ],
            }

    def publish(self):
        while True:
            self.changed.wait(1)
            self.changed.clear()
            data = self.snapshot()
            try:
                payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
            except (TypeError, ValueError):
                LOG.warning("Skipped an invalid brain telemetry frame")
            else:
                with self.condition:
                    self.frame = f"id: {data['seq']}\ndata: {payload}\n\n".encode()
                    self.closed = data["phase"] == "stopped"
                    self.condition.notify_all()
                if self.closed:
                    return
            time.sleep(0.04)


def phase(value, **config):
    feed = _current
    if feed is not None:
        with feed.lock:
            feed.phase = value
            feed.config.update(config)
        feed.changed.set()


def configure(**config):
    feed = _current
    if feed is not None:
        with feed.lock:
            feed.config.update(config)
        feed.changed.set()


def used_smart_turn(turn):
    feed = _current
    if feed is None:
        return False
    with feed.lock:
        last = feed.sensors.get("endpoint", {})
        return last.get("turn") == turn and last.get("reason") == "smart turn"


def sensor(name, **values):
    feed = _current
    if feed is not None:
        with feed.lock:
            feed.sensors[name] = dict(at=feed.now(), **values)
        feed.changed.set()


def metric(name, duration):
    feed = _current
    if feed is not None and math.isfinite(duration):
        with feed.lock:
            item = {"ms": round(duration, 1), "turn": turn_id(), "at": feed.now()}
            feed.metrics[name] = item
            # A rejected interruption must not replace the accepted turn's timings.
            if item["turn"] == feed.turn.get("id"):
                feed.accepted_metrics[name] = item
        feed.changed.set()


def accept(prompt, intent, look):
    """Only the accepted request reaches the browser, never tentative ASR."""
    feed = _current
    if feed is not None:
        with feed.lock:
            if feed.turn:
                feed.recent.append(
                    {key: feed.turn[key] for key in ("id", "request", "reply")}
                )
            feed.accepted_metrics = {
                name: metric
                for name, metric in feed.metrics.items()
                if metric["turn"] == turn_id()
            }
            feed.turn = {
                "id": turn_id(),
                "request": _text(prompt),
                "intent": intent,
                "look": look if isinstance(look, str) else "relative pose",
                "reply": "",
                "delivered": "",
                "status": "processing",
                "at": feed.now(),
            }
        feed.changed.set()


def update_turn(identity, *, reply="", delivered="", status=None):
    feed = _current
    if feed is None:
        return
    with feed.lock:
        if identity != feed.turn.get("id"):
            return
        for field, text in (("reply", reply), ("delivered", delivered)):
            if text:
                feed.turn[field] = _text((feed.turn[field] + " " + text).strip())
        if status and feed.turn["status"] == "processing":
            feed.turn["status"] = status
    feed.changed.set()


def start(node, label, *links, model="", detail="", background=False, turn=None):
    feed = _current
    if feed is None:
        return None
    key = next(_ids)
    op = {
        "id": key,
        "turn": turn_id() if turn is None else turn,
        "node": node,
        "label": label,
        "links": links,
        "model": model,
        "input": _text(detail),
        "status": "running",
        "startMs": feed.now(),
        "background": background,
    }
    with feed.lock:
        feed.active[key] = op
    feed.changed.set()
    return key


def finish(key, output="", status="complete", links=None):
    feed = _current
    if feed is None or key is None:
        return
    with feed.lock:
        op = feed.active.pop(key, None)
        if op is None or status == "exhausted":
            return
        result = dict(op, endMs=feed.now(), output=_text(output), status=status)
        if links is not None:
            result["links"] = links
        if op["background"]:
            feed.background[op["node"]] = result
        else:
            feed.history.append(result)
    feed.changed.set()


def mark(node, label, *links, output="", status="complete", **kwargs):
    if enabled():
        finish(start(node, label, *links, **kwargs), output, status)


@contextmanager
def span(node, label, *links, **kwargs):
    key = start(node, label, *links, **kwargs)
    result = {}
    try:
        yield result
    except BaseException:
        finish(key, status="failed")
        raise
    else:
        finish(key, **result)


class _Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Never log the session URL.

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404)

    def do_HEAD(self):
        # The event endpoint has no non-streaming representation.
        if urlsplit(self.path).path == "/api/v1/events":
            return self.send_error(405)
        return self._request(head=True)

    def do_GET(self):
        return self._request(head=False)

    def _request(self, *, head):
        address = self.server.address
        if (
            self.headers.get("Host") != address
            or self.headers.get("Origin", "http://" + address) != "http://" + address
        ):
            return self.send_error(403)
        url = urlsplit(self.path)
        if url.path != "/api/v1/events":
            path = Path(self.translate_path(self.path)).resolve()
            if not path.is_relative_to(Path(self.directory)):
                return self.send_error(403)
            return super().do_HEAD() if head else super().do_GET()
        if parse_qs(url.query).get("live") != [self.server.token]:
            return self.send_error(403)
        feed = self.server.feed
        self.connection.settimeout(3)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        previous = None
        try:
            while True:
                with feed.condition:
                    feed.condition.wait_for(
                        lambda last=previous: feed.frame is not last or feed.closed
                    )
                    frame, closed = feed.frame, feed.closed
                if frame is not None and frame is not previous:
                    self.wfile.write(frame)
                    previous = frame
                if closed:
                    return
        except OSError:
            return


def viewer_path():
    default = Path(__file__).resolve().parents[4] / "minerva_brain" / "dist"
    return Path(os.environ.get("MINERVA_BRAIN_DIST", default)).expanduser().resolve()


@contextmanager
def serve(config, *, directory=None, launch=True):
    global _current
    root = Path(directory).resolve() if directory is not None else viewer_path()
    if not (root / "index.html").is_file():
        raise FileNotFoundError(
            f"Missing {root}/index.html. Run npm run build in minerva_brain."
        )
    feed = Feed(config)
    host = "127.0.0.1"
    with ThreadingHTTPServer(
        (host, 0), partial(_Handler, directory=str(root))
    ) as server:
        server.address = f"{host}:{server.server_port}"
        server.token = secrets.token_urlsafe(24)
        server.feed = feed
        url = f"http://{server.address}/?live={server.token}#pipeline"
        writer = threading.Thread(target=feed.publish, name="brain-frames", daemon=True)
        http = threading.Thread(
            target=server.serve_forever, args=(0.1,), name="brain-http", daemon=True
        )
        writer.start()
        http.start()
        _current = feed
        set_turn(0)
        try:
            if launch:
                print(f"MINERVA Brain: {url}", flush=True)

                def open_tab():
                    try:
                        if webbrowser.open_new_tab(url):
                            return
                    except (OSError, webbrowser.Error, RuntimeError):
                        LOG.debug("Browser launch failed")
                    LOG.warning("Open the MINERVA Brain URL above in your browser.")

                threading.Thread(
                    target=open_tab, name="brain-browser", daemon=True
                ).start()
            yield url
        finally:
            phase("stopped")
            _current = None
            writer.join(timeout=1)
            server.shutdown()


def launch(stack, args):
    if not args.brain:
        return
    config = {
        "mic": "typed" if args.text else args.mic,
        "asr": "cohere" if args.asr == "cohere" else "qwen-asr",
        "llm": "gemma4" if args.llm.startswith("gemma4") else "bolt-e4b",
        "model": args.llm,
        "voice": "natural" if args.voice_effect == "none" else args.voice_effect,
        "gain": args.speech_gain_db,
        "wake": args.require_name,
        "smart": not args.no_smart_turn,
        "streaming": args.asr == "qwen" and not args.no_streaming_asr,
        "interrupt": not args.no_barge_in,
        "emotions": args.emotions_enabled,
        "autonomy": not args.no_autonomy,
        "tracking": not args.no_autonomy and not args.no_face_tracking,
    }
    try:
        stack.enter_context(serve(config))
    except (OSError, RuntimeError, ValueError) as exc:
        LOG.warning("MINERVA Brain unavailable: %s. Continuing without it.", exc)
