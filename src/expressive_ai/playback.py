"""Overlap Kokoro inference with paced WebRTC playback."""

import logging
import re
import time
from dataclasses import dataclass, field
from math import gcd
from queue import Empty, Queue
from threading import Event, Thread

import numpy as np
from scipy.signal import resample_poly

from . import brain

LOGGER = logging.getLogger(__name__)


@dataclass
class Response:
    generation: int
    started: float
    metric: object
    echo: object = None
    cancelled: Event = field(default_factory=Event)
    thinking_stop: Event = field(default_factory=Event)
    delivered: list = field(default_factory=list)
    queued_sentences: int = 0
    speaking_text: str = ""
    interrupted_at: float = 0.0
    synthesized: bool = False
    playing: bool = False
    speech_level: float = 0.0
    motion_count: int = 0
    last_motion_tag: str = ""
    preserve_view: bool = False
    motion_axes: frozenset[str] | None = None
    view_prompt: str | None = None
    motion_ready: Event = field(default_factory=Event)
    motion_started: bool = False
    emotions_enabled: bool = True
    turn_id: int = field(default_factory=brain.turn_id)
    speech_source: str | None = "llm"
    view_source: object = None
    playback_id: int | None = None
    direct_expression: bool = False

    def cancel(self):
        if not self.cancelled.is_set():
            self.interrupted_at = time.monotonic()
            self.cancelled.set()
            self.thinking_stop.set()
            brain.update_turn(self.turn_id, status="cancelled")


@dataclass
class Job:
    response: Response
    value: object


def trim_padding(audio):
    """Measure 10 ms frames at 24 kHz and keep 50/100 ms around speech."""
    if len(audio) < 3600:
        return audio
    frames = np.pad(audio, (0, -len(audio) % 240)).reshape(-1, 240)
    active = np.flatnonzero(np.mean(frames**2, axis=1) > 10 ** (-55 / 10))
    if not active.size:
        return audio
    return audio[max(0, active[0] - 5) * 240 : (active[-1] + 11) * 240]


def apply_speech_gain(samples, gain_db):
    if gain_db == 0:
        return samples
    boosted = samples * (10 ** (gain_db / 20))
    peaks = np.abs(boosted) > 0.75
    excess = (np.abs(boosted[peaks]) - 0.75) / 0.25
    boosted[peaks] = np.copysign(0.75 + 0.25 * np.tanh(excess), boosted[peaks])
    return boosted


def synthesize(pipeline, text, gain_db, effect, rate, channels):
    # Keep the written acronym in history but pronounce the name as a word.
    text = re.sub(r"\bM\.I\.N\.E\.R\.V\.A\b", "Minerva", text, flags=re.IGNORECASE)
    speed = 0.9 if effect == "machine" else 1.0
    factor = gcd(24000, rate)
    for _, _, audio in pipeline(text, voice="af_heart", speed=speed):
        if audio is None:
            continue
        if hasattr(audio, "detach"):
            audio = audio.detach().cpu().numpy()
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("Expected one mono waveform from Kokoro")
        if not np.any(audio):
            continue
        audio = trim_padding(audio)
        if effect in ("glados", "machine-classic"):
            from .voice import glados_voice

            audio = glados_voice(audio, monotone=effect == "machine-classic")
        mono = resample_poly(audio, rate // factor, 24000 // factor).astype(np.float32)
        if not np.isfinite(mono).all():
            raise ValueError("Invalid samples in synthesized speech")
        yield np.repeat(apply_speech_gain(mono, gain_db)[:, None], channels, axis=1)


def sentence_audio(pipeline, text, gain_db, effect, rate, channels, cancel):
    """Retry a failed first chunk once. Never repeat audio already queued."""
    for attempt in range(2):
        if cancel.is_set():
            return
        chunks = synthesize(pipeline, text, gain_db, effect, rate, channels)
        try:
            first = next(chunks, None)
            if first is None:
                raise ValueError("Kokoro returned no speech")
        except Exception as error:
            if attempt:
                raise
            LOGGER.warning("Retrying speech synthesis before playback: %s", error)
            continue
        yield first
        yield from chunks
        return


def stop_playback(media, response):
    brain.finish(
        response.playback_id, f"{len(response.delivered)} sentences delivered",
        "cancelled" if response.cancelled.is_set() else "complete",
    )
    response.playback_id = None
    brain.sensor("speaker", active=False, level=0)
    response.playing = False
    response.speech_level = 0.0
    if response.cancelled.is_set():
        try:
            if response.echo is not None:
                response.echo.flush()
            media.audio.clear_player()
            response.metric("interrupt", response.interrupted_at)
        except Exception:
            LOGGER.exception("Could not flush speaker")
    try:
        media.stop_playing()
    except Exception:
        LOGGER.exception("Could not stop speaker")


class Speaker:
    """Prime the WebRTC appsrc on the playback thread, before the first cue."""

    def __init__(self, media):
        self.media = media
        audio = getattr(media, "audio", None)
        # SDK 1.14 sets the ready flag before linking the audio elements.
        self.webrtc = (
            audio
            if isinstance(getattr(audio, "_audio_send_ready", None), bool)
            and callable(getattr(audio, "_push_appsrc_buffer", None))
            else None
        )
        self.source = None
        self.ready_at = 0.0

    def prime(self):
        if self.webrtc is None:
            return True
        src = getattr(self.webrtc, "_appsrc", None)
        if not self.webrtc._audio_send_ready or src is None:
            self.source = None
            return False
        if self.source is src:
            return True
        # Gst.CLOCK_TIME_NONE means there is no pipeline clock yet.
        if src.get_current_running_time() in (-1, 2**64 - 1):
            return False
        rate = self.media.get_output_audio_samplerate()
        channels = self.media.get_output_channels()
        silence = np.zeros((rate // 5, channels), np.float32)
        if self.webrtc._push_appsrc_buffer(silence) != 0:
            return False
        self.source = src
        self.ready_at = time.monotonic() + len(silence) / rate
        LOGGER.info("WebRTC speaker primed")
        return True

    def wait_ready(self, cancel, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not cancel.is_set():
            if self.prime():
                return not cancel.wait(max(0, self.ready_at - time.monotonic()))
            if time.monotonic() >= deadline:
                raise TimeoutError("Reachy speaker did not accept startup audio")
            cancel.wait(0.02)
        return False

    def push(self, block):
        if self.webrtc is None:
            self.media.push_audio_sample(block)
            return
        # The media manager discards Gst.FlowReturn. These blocks are already
        # F32LE in SDK channel order, so check the underlying push directly.
        status = self.webrtc._push_appsrc_buffer(block)
        if status != 0:
            self.source = None
            raise RuntimeError(f"WebRTC rejected speaker audio ({status})")


def play_blocks(pcm, media):
    """Only this worker writes or flushes the speaker. None marks shutdown."""
    speaker = Speaker(media)
    current = None
    deadline = 0.0
    previous_end = None
    background_prime = speaker.webrtc is not None
    while True:
        # Cancellation must also wake an idle player waiting for the next sentence.
        if current is not None and current.cancelled.is_set():
            stop_playback(media, current)
            current = None
        try:
            pending = background_prime and speaker.source is None
            item = pcm.get(timeout=0.02 if current or pending else None)
        except Empty:
            if current is None and pending:
                try:
                    speaker.prime()
                except Exception:
                    LOGGER.exception("Speaker warmup failed, retrying on first speech")
                    # Keep consuming PCM even if startup failed.
                    background_prime = False
            continue
        try:
            if item is None:
                if current:
                    stop_playback(media, current)
                return
            response, rate, block, sentence = item
            brain.set_turn(response.turn_id)
            if block is None:
                if current is response:
                    current.cancelled.wait(max(0, deadline - time.monotonic()))
                    stop_playback(media, current)
                    current = None
                continue
            if response.cancelled.is_set():
                continue
            if isinstance(block, str):
                if current is response:
                    response.cancelled.wait(max(0, deadline - time.monotonic()))
                    if not response.cancelled.is_set():
                        response.delivered.append(block)
                        brain.update_turn(response.turn_id, delivered=block)
                        response.speaking_text = ""
                        previous_end = deadline
                continue
            if current is None:
                if not speaker.wait_ready(response.cancelled):
                    continue
                media.start_playing()
                links = ["tts>speaker", "speaker>robot"]
                if response.echo is not None and not response.echo.failed:
                    links.append("speaker>mic")
                response.playback_id = brain.start(
                    "speaker", "Play speech", *links, detail=f"{rate} Hz · WebRTC"
                )
                current = response
                deadline = time.monotonic()
                previous_end = None
            # Keep at most one extra block in the WebRTC sender.
            if response.cancelled.wait(max(0, deadline - time.monotonic() - 0.02)):
                continue
            start = max(deadline, time.monotonic())
            if response.echo is not None and not response.echo.failed:
                response.echo.render(block[:, 0], start)
            level = min(1.0, float(np.sqrt(np.mean(block[:, 0] ** 2))) * 6)
            response.speech_level += 0.35 * (level - response.speech_level)
            speaker.push(block)
            brain.sensor("speaker", active=True, level=response.speech_level)
            if sentence is not None:
                response.speaking_text = sentence
            if previous_end is not None:
                response.metric("sentence_gap", previous_end)
                previous_end = None
            if not response.playing:
                response.playing = True
                response.metric("first_audio", response.started)
            deadline = start + len(block) / rate
        except Exception:
            LOGGER.exception("Audio playback failed")
            response.cancel()
        finally:
            pcm.task_done()


def measured_chunks(chunks, response, text, rate):
    """Time synthesis and DSP without counting waits for the speaker queue."""
    links = [response.speech_source + ">tts"] if response.speech_source else []
    while not response.cancelled.is_set():
        with brain.span(
            "tts", "Synthesize speech", *links, model="Kokoro-82M", detail=text
        ) as call:
            audio = next(chunks, None)
            if audio is None:
                call["status"] = "exhausted"
                return
            call["output"] = f"{len(audio) / rate:.2f} s · {rate} Hz"
            if response.cancelled.is_set():
                call["status"] = "cancelled"
        yield audio


def speech_generator(speech_queue, mini, pipeline, gain_db=0, voice_effect="none"):
    pcm = Queue(maxsize=100)
    player = Thread(target=play_blocks, args=(pcm, mini.media), name="playback")
    player.start()
    try:
        while True:
            job = speech_queue.get()
            try:
                if job is None:
                    return
                response, text = job.response, job.value
                brain.set_turn(response.turn_id)
                if text is None:
                    pcm.put((response, 0, None, None))
                    pcm.join()
                    continue
                if response.cancelled.is_set():
                    continue
                rate = mini.media.get_output_audio_samplerate()
                channels = mini.media.get_output_channels()
                if rate <= 0 or channels <= 0:
                    raise RuntimeError("Robot audio output is unavailable")
                size = max(1, rate // 50)
                sent = False
                synthesis_started = time.monotonic()
                chunks = sentence_audio(
                    pipeline,
                    text,
                    gain_db,
                    voice_effect,
                    rate,
                    channels,
                    response.cancelled,
                )
                if brain.enabled():
                    chunks = measured_chunks(chunks, response, text, rate)
                for audio in chunks:
                    if response.cancelled.is_set():
                        break
                    if not response.synthesized:
                        response.synthesized = True
                        response.metric("tts_compute", synthesis_started)
                        response.metric("first_synthesis", response.started)
                    for offset in range(0, len(audio), size):
                        if response.cancelled.is_set():
                            break
                        pcm.put(
                            (
                                response,
                                rate,
                                audio[offset : offset + size],
                                text if not sent else None,
                            )
                        )
                        sent = True
                if sent:
                    pcm.put((response, rate, text, None))
            except Exception:
                brain.update_turn(response.turn_id, status="failed")
                LOGGER.exception("Speech synthesis failed")
            finally:
                speech_queue.task_done()
    finally:
        pcm.put(None)
        player.join()
