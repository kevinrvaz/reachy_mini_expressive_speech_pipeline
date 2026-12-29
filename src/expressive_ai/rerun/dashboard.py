"""Functions composing the existing robot, camera, audio and Silero VAD flows."""
import logging
import time
from contextlib import ExitStack, contextmanager
from threading import Event, Lock, Thread

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from .. import brain
from .reachy_audio import audio_blueprint, stream_audio
from .reachy_camera import stream_camera
from .reachy_vad import create_vad, discard_vad, finish_vad, process_vad
from .reachy_view import ReachyMiniView, forward_logs

LOGGER = logging.getLogger(__name__)


def dashboard_blueprint(robot, timeline="time"):
    return rrb.Vertical(
        rrb.Horizontal(
            robot.blueprint(logs=False),
            rrb.Spatial2DView(name="Live camera", origin="/camera"),
        ),
        rrb.Horizontal(
            audio_blueprint(volume=0, timeline=timeline),
            rrb.Vertical(
                rrb.TimeSeriesView(name="Silero VAD — speech probability", origin="/vad",
                                  contents=["/vad/probability", "/vad/active", "/vad/start_threshold", "/vad/stop_threshold", "/vad/listening"]),
                rrb.AudioView(name="VAD captured speech", origin="/vad/capture", contents=["/vad/capture"],
                              playback=rrb.AudioPlayback(volume=0)),
            ),
        ),
        rrb.TimeSeriesView(name="Conversation latency (ms)", origin="/latency"),
        rrb.TextLogView(name="Live logs", origin="/logs"),
        row_shares=[4, 4, 2, 1],
    )


def capture_motors(mini, robot, stop):
    last_warning = -float('inf')
    while not stop.is_set():
        try:
            head, antennas = mini.get_current_joint_positions()
            pose = mini.get_current_head_pose()
            if brain.enabled():
                from ..body import pose_values
                values = pose_values(pose.reshape(4, 4), antennas, head[0])
                joints = np.degrees([*head, *antennas])
                if len(joints) == 9 and np.isfinite(values).all() and np.isfinite(joints).all():
                    # SDK order is right, left. Name both sides explicitly on the wire.
                    names = ("body", "yaw", "pitch", "roll", "x", "y", "z", "right", "left")
                    brain.sensor("robot", pose=dict(zip(names, values.round(3).tolist())),
                                 joints=joints.round(3).tolist(), online=True)
            if robot is not None:
                robot.log_state({"head_joints": head, "antennas_position": antennas,
                                 "head_pose": {"m": pose.reshape(-1).tolist()}})
        except Exception:
            brain.sensor("robot", online=False)
            if time.monotonic() - last_warning > 5:
                LOGGER.exception("Motor telemetry unavailable")
                last_warning = time.monotonic()
        stop.wait(1 / 30)


class Latency:
    recording = None

    def __call__(self, name, started):
        duration = 1000 * (time.monotonic() - started)
        LOGGER.info("%s: %.1f ms", name, duration)
        brain.metric(name, duration)
        rec = self.recording
        if rec is not None:
            try:
                rec.set_time("time", timestamp=time.time())
                rec.log("latency/" + name, rr.Scalars(duration))
            except Exception:
                LOGGER.warning("Unable to record latency", exc_info=True)


@contextmanager
def live_dashboard(mini, *, spawn=True, save=None, audio=True, vad=None, on_utterance=None, listening=None, listener=None, microphone=None, smart_turn=None, metrics=None, vad_silence_seconds=1.5, max_utterance_seconds=60):
    """Share one robot connection and expose a recent frame getter for Gemma.

    Exiting stops all capture threads before the caller closes the robot. SDK
    reads must return for shutdown to complete. No transcription is performed.
    """
    if audio and vad is None:
        vad = create_vad(silence_seconds=vad_silence_seconds, max_utterance_seconds=max_utterance_seconds)
    if on_utterance is not None:
        vad["on_utterance"] = on_utterance
    if listener is not None:
        def submit(samples, timestamp):
            if listener.debug_asr:
                duration = len(samples) / 16000
                span = vad["timestamp"] - timestamp
                print(f"Mic capture: {duration:.2f}s of PCM over {span:.2f}s on the input timeline", flush=True)
            listener.endpoint_delay = vad["silent"] / 16000
            listener.finish(samples, timestamp)

        vad["on_utterance"] = submit
        vad["accepting"] = listening.is_set
        vad["on_start"] = listener.begin
        vad["on_chunk"] = listener.feed if listener.streaming else None
        vad["smart_turn"] = smart_turn
    stop, lock = Event(), Lock()
    latest = [None, 0.0]
    threads = []

    next_report = 0.0
    peak = 0.0

    def discard_capture():
        discard_vad(vad)
        brain.sensor("mic", listening=False, active=False, level=0)
        if listener is not None:
            listener.discard_capture()

    def microphone_samples(samples, rate, timestamp):
        nonlocal next_report, peak
        if listener is not None and listener.debug_asr:
            peak = max(peak, float(np.max(np.abs(samples))))
            now = time.monotonic()
            if now >= next_report:
                state = "paused" if not listening.is_set() else "speech" if vad["active"] else "listening"
                print(f"Microphone: {state}, peak {20 * np.log10(max(peak, 1e-6)):.1f} dBFS", flush=True)
                next_report = now + 5
                peak = 0.0
        if rec is not None:
            rec.set_time("time", timestamp=timestamp)
        if listener is not None and listener.echo is not None and not listener.echo.failed:
            try:
                samples, timestamp = listener.echo.capture(samples, timestamp)
                if not len(samples):
                    return
            except Exception:
                LOGGER.exception("Echo cancellation failed, disabling interruptions")
                listener.disable_interruptions()
        if rec is not None:
            rec.log("vad/listening", rr.Scalars(int(listening is None or listening.is_set())))
        if listening is not None and not listening.is_set():
            # Keep raw microphone logging, but discard speech captured during
            # ASR/response playback so the robot cannot enqueue its own reply.
            if vad["active"] or vad["rate"] is not None:
                discard_capture()
            if rec is not None:
                rec.log("vad/active", rr.Scalars(0))
            if brain.enabled():
                brain.sensor("mic", listening=False, active=False, level=0)
            return
        try:
            process_vad(vad, rec, samples, rate, timestamp)
        except Exception:
            discard_capture()
            raise

    def remember_frame(frame, timestamp):
        if brain.enabled():
            brain.sensor("camera", width=frame.shape[1], height=frame.shape[0], online=True)
        with lock:
            latest[:] = [frame, time.monotonic()]

    def get_frame(*, after=None):
        with lock:
            if after is not None and latest[1] <= after:
                return None
            if latest[0] is None or time.monotonic() - latest[1] > 1:
                return None
            return latest[0].copy()

    def run(name, target, *args, **kwargs):
        def worker():
            delay = 0.25
            retry = False
            while not stop.is_set():
                started = time.monotonic()
                try:
                    if retry and name == "microphone" and microphone is not None:
                        microphone.restart()
                    target(*args, **kwargs)
                    return
                except Exception:
                    if stop.is_set():
                        return
                    if name == "microphone":
                        discard_capture()
                    elif name == "camera":
                        brain.sensor("camera", online=False)
                        with lock:
                            latest[:] = [None, 0.0]
                    if time.monotonic() - started > 5:
                        delay = 0.25
                    LOGGER.exception("%s capture failed, retrying in %gs", name, delay)
                    if stop.wait(delay):
                        return
                    delay = min(5, delay * 2)
                    retry = True
        thread = Thread(target=worker, name=name, daemon=True)
        thread.start()
        threads.append(thread)

    # Camera freshness, audio timing, VAD and retry logic are shared. Only
    # allocate Rerun's encoder, recording buffers and URDF when requested.
    with ExitStack() as stack:
        rec = robot = None
        if spawn or save:
            rec = stack.enter_context(rr.RecordingStream("expressive_ai_dashboard"))
            sinks = []
            if spawn:
                rec.spawn(connect=False, memory_limit="1GB")
                sinks.append(rr.GrpcSink())
            if save:
                sinks.append(rr.FileSink(save))
            rec.set_sinks(*sinks)
            robot = stack.enter_context(ReachyMiniView(rec))
            stack.enter_context(forward_logs(rec))
            rec.send_blueprint(dashboard_blueprint(robot))
        if metrics is not None:
            metrics.recording = rec
        try:
            run("camera", stream_camera, mini, rec, stop=stop, on_frame=remember_frame)
            if audio:
                run("microphone", stream_audio, mini, rec, stop=stop,
                    on_samples=microphone_samples, microphone=microphone, on_stall=discard_capture)
            if robot is not None or brain.enabled():
                run("motors", capture_motors, mini, robot, stop)
            yield get_frame
        finally:
            if metrics is not None:
                metrics.recording = None
            stop.set()
            for thread in threads:
                thread.join()
            if vad is not None:
                vad["on_utterance"] = None
                finish_vad(vad, rec)
            if rec is not None:
                rec.flush()
