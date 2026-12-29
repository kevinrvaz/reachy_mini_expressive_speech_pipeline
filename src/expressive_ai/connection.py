"""Keep the robot's command socket independent of the live WebRTC session."""

import logging
import time
from threading import Event, Lock, Thread

from websockets.exceptions import ConnectionClosed

LOGGER = logging.getLogger(__name__)


class ControlUnavailable(ConnectionError):
    """The control socket is unavailable or a command lost its acknowledgement."""


class MotionControl:
    """Recover the SDK control channel without repeating an uncertain command."""

    def __init__(self, mini, *, antennas_enabled=True):
        self.mini = mini
        self.antennas_enabled = antennas_enabled
        self.lock = Lock()
        self.generation = 0
        self.last_gaze = None
        self.offline = Event()
        self.stop = Event()
        self.worker = Thread(target=self._monitor, name="reachy-control", daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join()

    def _command(self, method, /, *args, **kwargs):
        with self.lock:
            if self.offline.is_set():
                raise ControlUnavailable("Robot control is reconnecting")
            try:
                return method(*args, **kwargs)
            except (ConnectionError, ConnectionClosed, TimeoutError) as exc:
                self.offline.set()
                raise ControlUnavailable("Robot command interrupted") from exc

    def available(self):
        client = getattr(self.mini, "client", None)
        return (
            not self.offline.is_set()
            and getattr(client, "_is_alive", True) is not False
        )

    def wait_ready(self, timeout=4.0, *, cancel=None):
        """Wait before submitting an explicit turn. Never replay a sent task."""
        deadline = time.monotonic() + timeout
        while not self.available():
            if cancel is not None and cancel.is_set():
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self.stop.wait(min(0.05, remaining)):
                raise ControlUnavailable("Robot control is reconnecting")

        return cancel is None or not cancel.is_set()

    def get_pose(self):
        def read():
            joints, antennas = self.mini.get_current_joint_positions()
            return self.mini.get_current_head_pose().reshape(4, 4), joints, antennas

        return self._command(read)

    def sleeping(self, *, include_partial=False):
        """Check the sleep pose, or return None without telemetry."""
        if not self.available() or getattr(self.mini, "client", None) is None:
            return None
        try:
            head, _, antennas = self.get_pose()
            # SDK sleep is z=-44 mm. With antenna motion disabled the
            # antennas stay at their current angles instead of folding.
            lowered = bool(head[2, 3] < -0.035)
            if not self.antennas_enabled:
                return lowered
            folded = bool(antennas[0] < -2.5 and antennas[1] > 2.5)
            # Only an explicit wake may restore a partial pose left by a
            # previous run with --no-emotions. Never move on startup.
            return (lowered or folded) if include_partial else (lowered and folded)
        except ControlUnavailable:
            return None
        except Exception:
            LOGGER.warning("Unable to determine robot sleep pose", exc_info=True)
            return None

    def _target(self, send, *args, **kwargs):
        # Full poses include both antenna angles even for head-only gestures.
        # Omit them at the SDK boundary so the daemon keeps their positions.
        if not self.antennas_enabled:
            if args:
                # Also handle SDK-style positional goto_target calls.
                fields = ("head", "antennas", "duration", "method", "body_yaw")
                kwargs.update(zip(fields[: len(args)], args, strict=True))
                args = ()
            kwargs.pop("antennas", None)
            if kwargs.get("head") is None and kwargs.get("body_yaw") is None:
                return
        return self._command(send, *args, **kwargs)

    def goto_target(self, *args, **kwargs):
        return self._target(self.mini.goto_target, *args, **kwargs)

    def set_target(self, **kwargs):
        return self._target(self.mini.set_target, **kwargs)

    def goto_sleep(self):
        if self.antennas_enabled:
            return self._command(self.mini.goto_sleep)
        # The SDK's built-in power routines explicitly move both antennas.
        from reachy_mini.reachy_mini import INIT_HEAD_POSE, SLEEP_HEAD_POSE

        self.goto_target(head=INIT_HEAD_POSE, body_yaw=0.0, duration=1.2)
        self.mini.media.play_sound("go_sleep.wav")
        self.goto_target(head=SLEEP_HEAD_POSE, body_yaw=0.0, duration=2.0)

    def wake_up(self):
        if self.antennas_enabled:
            return self._command(self.mini.wake_up)
        from reachy_mini.reachy_mini import INIT_HEAD_POSE

        self.goto_target(head=INIT_HEAD_POSE, body_yaw=0.0, duration=2.0)
        self.mini.media.play_sound("wake_up.wav")

    def _monitor(self):
        delay = 1
        while not self.stop.wait(0.5):
            client = getattr(self.mini, "client", None)
            # The SDK heartbeat thread updates this flag. Avoid polling
            # is_connected() on healthy links because it clears the heartbeat.
            if client is None or (
                not self.offline.is_set() and getattr(client, "_is_alive", True)
            ):
                continue
            self.offline.set()
            try:
                self._recover(client)
            except Exception as error:
                LOGGER.warning(
                    "Robot control unavailable (%s), retrying in %ds",
                    error,
                    delay,
                    exc_info=True,
                )
                self.stop.wait(delay)
                delay = min(10, delay * 2)
                continue
            delay = 1

    def _recover(self, old):
        # A Wi-Fi stall can miss one heartbeat without closing the WebSocket.
        if old.is_connected():
            if getattr(old, "_is_alive", True):
                self.offline.clear()
                LOGGER.info("Robot control heartbeat restored")
            return

        if self.stop.is_set():
            return
        from reachy_mini.io.ws_client import WSClient

        LOGGER.warning("Reconnecting robot control at %s:%s", old.host, old.port)
        new = WSClient(old.host, old.port)
        try:
            new.wait_for_connection(timeout=5)
            # Never swap between send_task_request and wait_for_task_completion.
            with self.lock:
                if self.stop.is_set():
                    new.disconnect()
                    return
                self.mini.client = new
                try:
                    self.mini.set_automatic_body_yaw(True)
                except Exception:
                    self.mini.client = old
                    raise
                self.generation += 1
                self.offline.clear()
        except Exception:
            new.disconnect()
            raise
        old.disconnect()
        LOGGER.info("Robot control reconnected")
