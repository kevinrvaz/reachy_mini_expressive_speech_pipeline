"""Notebook-style Silero VAD and utterance capture, displayed in Rerun."""

import logging
import math
import time
from collections import deque

import numpy as np
import rerun as rr

from .. import brain
from .reachy_audio import log_audio_segment

LOGGER = logging.getLogger(__name__)


def create_vad(
    score=None,
    reset=None,
    on_utterance=None,
    *,
    on_start=None,
    on_chunk=None,
    smart_turn=None,
    silence_seconds=1.5,
    max_utterance_seconds=60,
):
    if not math.isfinite(silence_seconds) or silence_seconds <= 0:
        raise ValueError("silence_seconds must be finite and positive")
    if (
        not math.isfinite(max_utterance_seconds)
        or max_utterance_seconds <= silence_seconds
    ):
        raise ValueError("max_utterance_seconds must exceed silence_seconds")
    if score is None:
        import torch

        model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )

        def score(frame):
            with torch.inference_mode():
                return model(torch.from_numpy(frame), 16000).item()

        reset = model.reset_states
    return {
        "silence_seconds": silence_seconds,
        "max_utterance_seconds": max_utterance_seconds,
        "on_start": on_start,
        "on_chunk": on_chunk,
        "smart_turn": smart_turn,
        "prediction": None,
        "sent": 0,
        "score": score,
        "reset": reset,
        "on_utterance": on_utterance,
        "buffer": np.empty(0, np.float32),
        "prefix": deque(maxlen=9),  # 256 ms before the trigger plus its frame
        "captured": [],
        "active": False,
        "silent": 0,
        "timestamp": None,
        "expected": None,
        "start": None,
        "rate": None,
        "resampler": None,
    }


def discard_vad(state):
    """Forget unfinished audio on pause or loss of capture, without submitting it."""
    state["rate"] = state["expected"] = None
    state["buffer"] = np.empty(0, np.float32)
    state["prediction"] = None
    state["captured"] = []
    state["active"] = False
    state["sent"] = state["silent"] = 0
    state["prefix"].clear()


def finish_vad(state, rec, *, timeline="time", reason="shutdown"):
    if state["captured"]:
        samples = np.concatenate(state["captured"])
        if brain.audio_enabled():
            brain.sensor("mic", level=0, listening=True, active=False)
            brain.metric("endpoint", state["silent"] / 16)
            brain.sensor("endpoint", reason=reason, turn=brain.turn_id())
            brain.mark("vad", "Speech endpoint", output=reason)
        if rec is not None:
            log_audio_segment(
                rec,
                samples,
                16000,
                timestamp=state["start"],
                entity_path="vad/capture",
                timeline=timeline,
            )
            rec.set_time(timeline, timestamp=state["start"] + len(samples) / 16000)
            rec.log(
                "logs/vad",
                rr.TextLog(
                    f"VAD capture ended: {reason} ({len(samples) / 16000:.2f}s)",
                    level="INFO",
                ),
            )
            rec.log("vad/active", rr.Scalars(0))
            rec.log("latency/endpoint", rr.Scalars(state["silent"] / 16))
        if state.get("on_utterance") is not None:
            state["on_utterance"](samples, state["start"])
    state["prediction"] = None
    state["sent"] = 0
    state["captured"] = []
    state["active"] = False
    state["silent"] = 0
    state["prefix"].clear()


def process_vad(state, rec, samples, rate, timestamp, *, timeline="time"):
    # A clock correction neither adds silence nor erases silence already
    # observed. Frequent WebRTC re-anchors must not starve end-of-speech.
    gap = state["expected"] is not None and abs(timestamp - state["expected"]) > 0.05
    if state["rate"] == rate == 16000 and gap:
        # Keep the partial 512-sample window and Silero's recurrent state.
        state["timestamp"] = timestamp - len(state["buffer"]) / 16000
    elif state["rate"] != rate or gap:
        state["prefix"].clear()
        state["buffer"] = np.empty(0, np.float32)
        state["timestamp"] = timestamp
        state["rate"] = rate
        if rate != 16000:
            import av

            state["resampler"] = av.AudioResampler(
                format="fltp", layout="mono", rate=16000
            )
        if state["reset"] is not None:
            state["reset"]()
    state["expected"] = timestamp + len(samples) / rate
    mono = samples.mean(axis=1) if samples.ndim > 1 else samples
    if rate != 16000:
        import av

        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(mono[None, :], dtype=np.float32),
            format="fltp",
            layout="mono",
        )
        frame.sample_rate = rate
        converted = state["resampler"].resample(frame)
        if not converted:
            return
        mono = np.concatenate([f.to_ndarray().reshape(-1) for f in converted])
    state["buffer"] = np.concatenate((state["buffer"], mono)).astype(np.float32)
    while len(state["buffer"]) >= 512:
        if state.get("accepting") and not state["accepting"]():
            state["buffer"] = np.empty(0, np.float32)
            state["rate"] = None
            break
        frame = state["buffer"][:512].copy()
        state["buffer"] = state["buffer"][512:]
        at = state["timestamp"]
        state["timestamp"] += 512 / 16000
        started = time.monotonic() if brain.audio_enabled() else None
        confidence = float(state["score"](frame))
        elapsed = (time.monotonic() - started) * 1000 if started is not None else 0
        state["prefix"].append(frame)
        if not state["active"]:
            if confidence > 0.5:
                if state["on_start"]:
                    state["on_start"]()
                state["active"] = True
                state["prediction"] = None
                state["sent"] = 0
                state["silent"] = 0
                state["captured"] = list(state["prefix"])
                state["lead_frames"] = len(state["prefix"]) - 1
                state["start"] = at - (len(state["prefix"]) - 1) * 512 / 16000
        else:
            state["captured"].append(frame)
            state["silent"] = 0 if confidence > 0.35 else state["silent"] + 512
        if brain.audio_enabled() and math.isfinite(confidence):
            level = float(np.sqrt(np.mean(frame ** 2)))
            brain.sensor("mic", level=min(1., level), probability=confidence,
                         ms=round(elapsed, 2), listening=True, active=state["active"])
        if rec is not None:
            rec.set_time(timeline, timestamp=at)
            rec.log("vad/probability", rr.Scalars(confidence))
            rec.log("vad/active", rr.Scalars(int(state["active"])))
            rec.log("vad/start_threshold", rr.Scalars(0.5))
            rec.log("vad/stop_threshold", rr.Scalars(0.35))
        if state["active"]:
            captured = state["captured"]
            # Decode short requests once so an early guess cannot fix the prefix.
            # Start streaming longer requests after 4 s, then every 512 ms.
            batch_frames = 125 if not state["sent"] else 16
            if state["on_chunk"] and len(captured) - state["sent"] >= batch_frames:
                state["on_chunk"](
                    np.concatenate(captured[state["sent"] :]), state["start"]
                )
                state["sent"] = len(captured)
            silence = state["silent"] / 16000
            # A single syllable ("Hey") may precede the rest of the name.
            speech_samples = (len(captured) - state["lead_frames"]) * 512 - state[
                "silent"
            ]
            pause = 0.48 if speech_samples < 5120 else 0.25
            if not silence:
                state["prediction"] = None
            if silence > state["silence_seconds"]:
                finish_vad(state, rec, timeline=timeline, reason="silence")
            elif len(captured) * 512 >= state["max_utterance_seconds"] * 16000:
                finish_vad(state, rec, timeline=timeline, reason="maximum duration")
            elif silence >= pause and state["smart_turn"]:
                # A prediction belongs to one continuous pause only.
                try:
                    if state["prediction"] is None:
                        state["prediction"] = state["smart_turn"](
                            np.concatenate(captured[-250:])
                        )
                    prediction = state["prediction"]
                    if prediction.done() and prediction.result():
                        finish_vad(state, rec, timeline=timeline, reason="smart turn")
                except Exception:
                    LOGGER.exception("Smart Turn disabled after prediction failure")
                    state["smart_turn"] = None
                    brain.configure(smart=False)
