"""Local turn detection, echo cancellation and streaming recognition."""

import logging
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from queue import Queue
from threading import Event, Lock

import numpy as np

from . import brain
from .body import ADDRESS, CURRENT_VIEW, direct_request

LOGGER = logging.getLogger(__name__)

COHERE_MODEL = "nativ-community/cohere-transcribe-2.0-4bit"

FULL_GREETING = re.compile(r"^hey[\s,.!?-]+minerva\b", re.IGNORECASE)
MISHEARD_GREETING = re.compile(
    r"^(?:he[\s,]+minerva\b|hey[\s,]+norway(?=[,.!?]|$)|"
    r"him and (?:our|narva)(?=\W+can you hear me\W*$))",
    re.IGNORECASE,
)

# The classifier still decides the intent. Limit which utterances can
# authorize an immediate power or interruption command, even if it guesses.
CONTROL_REQUEST = re.compile(
    r"^(?:(?:okay|hey|please|now)[\s,]+)*"
    r"(?:(?:(?:can|could|would|will) you|i (?:need|want) you to|"
    r"(?:it['’]s )?time (?:for you )?to)[\s,]+)?(?:(?:please|just|kindly)[\s,]+)*"
    r"(?:(?P<sleep>go (?:back )?to sleep|sleep|take a (?:short )?nap|go to bed|(?:go into|enter) sleep mode|rest)|"
    r"(?P<wake>wake(?: yourself)? up|wake|wakeup|rise and shine)|"
    r"(?P<stop>stop(?: (?:talking|speaking|moving|that|it))?|be (?:quiet|silent)|"
    r"quiet|silence|shut up|pause(?: (?:speaking|talking))?|enough))"
    r"(?:[\s,]+(?:please|now|for (?:now|me|a while|a bit)|right now|minerva|thank you))*[.!?,]*$",
    re.IGNORECASE,
)


def repair_idle_greeting(text):
    """Require a complete, recognizable request for ambiguous ASR prefixes."""
    clipped_view = re.match(r"^in herva[,!. ]+(.+)$", text, re.IGNORECASE)
    if clipped_view and CURRENT_VIEW.fullmatch(clipped_view[1]):
        return "Hey Minerva, " + clipped_view[1]
    if re.fullmatch(r"(?:minerva|him and narva)[.!?,]*", text, re.IGNORECASE):
        return "Hey Minerva"
    clipped = re.match(
        r"^(?:him and narva|here in alpha|eminerva)[,!. ]+(.+)$", text, re.IGNORECASE
    )
    if clipped and direct_request(clipped[1], allow_bare=True):
        return "Hey Minerva, " + clipped[1]
    return MISHEARD_GREETING.sub("Hey Minerva", text, count=1)


def view_retry(text, previous):
    """Repeat only a stationary observation. Never replay a physical action."""
    if (
        previous
        and previous.view_prompt
        and re.fullmatch(
            r"(?:(?:can|could|would) you )?(?:please )?(?:try|look|check) again(?:,? please)?[.!?]*",
            ADDRESS.sub("", text.strip()),
            re.IGNORECASE,
        )
    ):
        return previous.view_prompt
    return None


def matches_playback(text, response):
    """Allow VAD to split or join sentences that the speaker actually started."""

    def tokens(value):
        value = re.sub(
            r"\b(?:m\.i\.n\.e\.r\.v\.a\b|minrva\b)", "minerva", value.casefold()
        )
        return re.findall(r"\w+", value)

    words = tokens(text)
    if not words:
        return False
    protected = {"hey", "minerva", "stop", "sleep", "wake"} & set(words)
    lines = [*response.delivered, response.speaking_text]
    if len(words) == 1 or (len(words) == 2 and protected):
        # The speaker can repeat a greeting or command verbatim. Match
        # only an entire current or most recently completed line for these
        # short phrases, never a mention in a longer explanation.
        return any(words == tokens(line) for line in lines[-2:])
    spoken = tokens(" ".join(lines))
    if not spoken:
        return False
    matches = SequenceMatcher(None, words, spoken, autojunk=False).get_matching_blocks()
    if any(block.size == len(words) for block in matches):
        return True
    # Permit a few ASR mistakes in long echoes, but never suppress an added
    # greeting or control command on the basis of a fuzzy match.
    if protected:
        return False
    # A short spoken sentence can come back with one mistranscribed word.
    # Require a whole line of the same length, not a similar user follow-up.
    if 5 <= len(words) < 12 and not direct_request(text, allow_bare=True):
        for line in lines:
            original = tokens(line)
            if (
                len(words) == len(original)
                and sum(a != b for a, b in zip(words, original)) == 1
            ):
                return True
    # A VAD split can clip the last word ("vision and a..." for "assistance").
    if len(words) >= 3 and any(
        block.a == 0
        and block.size == len(words) - 1
        and block.b + block.size < len(spoken)
        and spoken[block.b + block.size].startswith(words[-1])
        for block in matches
    ):
        return True
    if len(words) < 12:
        return False
    return sum(block.size for block in matches if block.size >= 3) >= 0.8 * len(words)


def remove_playback(text, response):
    """Keep a distinct interruption when VAD joins it to speaker audio."""
    if matches_playback(text, response):
        return ""
    for boundary in re.finditer(
        r"(?<=[.!?])\s+|\s+(?=hey[\s,.!?-]+minerva\b)", text, re.IGNORECASE
    ):
        request = text[boundary.end() :]
        if not (FULL_GREETING.match(request) or CONTROL_REQUEST.fullmatch(request)):
            continue
        if matches_playback(text[: boundary.start()], response):
            return request
    return text


class SmartTurn:
    """Run the same CPU Smart Turn v3.2 model as speech-to-speech."""

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import WhisperFeatureExtractor

        path = hf_hub_download("pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            path, options, providers=["CPUExecutionProvider"]
        )
        self.key = self.session.get_inputs()[0].name
        self.extractor = WhisperFeatureExtractor(chunk_length=8)
        self(np.zeros(16000, np.float32))

    def __call__(self, samples):
        tail = samples[-128000:]
        features = self.extractor(
            np.pad(tail, (128000 - len(tail), 0)),
            sampling_rate=16000,
            return_tensors="np",
            do_normalize=True,
        ).input_features
        result = self.session.run(None, {self.key: features.astype(np.float32)})
        probability = float(result[0].flat[0])
        if not np.isfinite(probability):
            raise ValueError("Invalid Smart Turn probability")
        if brain.turn_id():
            brain.sensor("turn", probability=probability, turn=brain.turn_id())
        return probability > 0.5


class Echo:
    """Align outgoing mono PCM with timestamped microphone frames for WebRTC AEC."""

    def __init__(self, media):
        from pywebrtc_audio import AudioProcessor

        if (
            media.get_input_audio_samplerate() != 16000
            or media.get_output_audio_samplerate() != 16000
        ):
            raise ValueError("Barge-in requires Reachy's 16 kHz audio")
        if not callable(getattr(media.audio, "clear_player", None)):
            raise TypeError("Speaker cannot flush queued audio")
        self.processor = AudioProcessor(
            sample_rate=16000, echo_cancellation=True, stream_delay_ms=0
        )
        self.lock = Lock()
        self.reference = deque(maxlen=150)
        self.echo_until = -float("inf")
        self.remainder = np.empty(0, np.float32)
        self.expected = None
        self.offset = time.time() - time.monotonic()
        self.failed = False

    def render(self, mono, start):
        with self.lock:
            timestamp = start + self.offset
            self.reference.append((timestamp, mono.copy()))
            self.echo_until = timestamp + len(mono) / 16000 + 0.5

    def flush(self):
        with self.lock:
            self.reference.clear()

    def capture(self, samples, timestamp):
        # No echo can originate from idle playback. Avoid filtering quiet
        # speech, but keep the canceller running for the speaker's tail.
        with self.lock:
            if timestamp >= self.echo_until:
                self.reference.clear()
                self.remainder = np.empty(0, np.float32)
                self.expected = None
                return samples, timestamp
        if self.expected is not None and abs(timestamp - self.expected) > 0.01:
            self.remainder = np.empty(0, np.float32)
        self.expected = timestamp + len(samples) / 16000
        start = timestamp - len(self.remainder) / 16000
        mono = samples.mean(axis=1) if samples.ndim == 2 else samples
        audio = np.concatenate((self.remainder, mono))
        count = len(audio) // 160 * 160
        self.remainder = audio[count:]
        if not count:
            return audio[:0], start
        reference = np.zeros(count, np.float32)
        with self.lock:
            while self.reference:
                at, block = self.reference[0]
                offset = round((at - start) * 16000)
                if offset >= count:
                    break
                lo, hi = max(offset, 0), min(count, offset + len(block))
                if hi > lo:
                    reference[lo:hi] = block[lo - offset : hi - offset]
                if offset + len(block) > count:
                    break
                self.reference.popleft()

        def pcm(data):
            return np.rint(np.clip(data, -1, 1) * 32767).astype(np.int16)

        cleaned = self.processor.process(pcm(audio[:count]), pcm(reference))
        return cleaned.astype(np.float32) / 32768, start


def optional(factory, description):
    try:
        return factory()
    except Exception as error:
        LOGGER.warning(
            "%s unavailable, using fallback: %s", description, error, exc_info=True
        )
        return None


class Listener:
    """Serialize MLX calls off the capture thread. Only final transcripts can cancel."""

    def __init__(
        self,
        classify,
        metric,
        streaming=True,
        *,
        debug_asr=False,
        asr="qwen",
        require_name=True,
    ):
        self.asr = asr
        self.require_name = require_name
        self.debug_asr = debug_asr
        self.classify = classify
        self.metric = metric
        self.streaming = streaming and asr == "qwen"
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="recognition")
        self.ready = Queue()
        self.capture_turn = self.ready_turn = self._deferred_turn = 0
        self.listening = Event()
        self.hearing = Event()
        self.active = None
        self.candidate = None
        self.onset = None
        self.last_playback = None
        self.playback_tail_until = 0.0
        self.followup_until = 0.0
        self.echo_candidate = None
        self.endpoint_delay = 0.0
        self.echo = None
        self.session = None
        self.state = None
        self.key = None
        self.pending = Event()
        # VAD, recognition and the conversation loop can all finish a turn.
        # Serialize the handoff only, never model calls or playback.
        self._gate = Lock()
        self._deferred = None
        self.closed = False

    def warmup(self):
        if self.asr == "cohere":
            try:
                from mlx_audio.stt import load
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "Cohere requires MLX Audio. Run uv run --with-requirements "
                    "cohere.txt expressive-ai --asr cohere"
                ) from exc
            import mlx.core as mx

            LOGGER.info("Loading local ASR %s (whole utterances)", COHERE_MODEL)
            # Limit reusable buffers without limiting active weight allocations.
            mx.set_cache_limit(256 * 1024**2)
            self.session = load(COHERE_MODEL)
            self._transcribe(np.zeros(16000, np.float32))
            LOGGER.info(
                "MLX after Cohere warmup: %.0f MiB active, %.0f MiB cached, %.0f MiB peak",
                mx.get_active_memory() / 1024**2,
                mx.get_cache_memory() / 1024**2,
                mx.get_peak_memory() / 1024**2,
            )
        else:
            from mlx_qwen3_asr import Session

            self.session = Session(model="Qwen/Qwen3-ASR-1.7B")
            self._transcribe(np.zeros(8000, np.float32))

    def _transcribe(self, samples):
        if self.asr == "cohere":
            result = self.session.generate(
                np.ascontiguousarray(samples, dtype=np.float32),
                sample_rate=16000,
                language="en",
                transcript_mode="verbatim",
                word_timestamps=False,
            )
        else:
            result = self.session.transcribe(samples, language="English")
        return result.text.strip()

    def start_response(self, response):
        with self._gate:
            self.active = response
            self._resume()

    def end_response(self):
        with self._gate:
            if self.active is not None and (
                self.active.delivered or self.active.speaking_text
            ):
                self.last_playback = self.active
                now = time.monotonic()
                self.playback_tail_until = now + 0.75
                # Keep a cancelled response for matching its trailing audio,
                # without reopening unnamed follow-ups after a stop.
                finished = self.active.delivered and not self.active.cancelled.is_set()
                self.followup_until = now + 12 if finished else 0.0
            self.active = None
            self._resume()

    def begin(self):
        with self._gate:
            if self.closed or not self.listening.is_set():
                return
            self.capture_turn = brain.new_turn()
            brain.set_turn(self.capture_turn)
            self.onset = time.monotonic()
            self.candidate = self.active
            # Check the onset, since ASR can finish well after speaker playback.
            self.echo_candidate = (
                self.last_playback if self.onset < self.playback_tail_until else None
            )
            # Keep recognizing interruptions, but don't wiggle at our own speaker.
            if self.candidate is None and self.echo_candidate is None:
                self.hearing.set()
        print("Speech detected...", flush=True)

    def discard_capture(self):
        """Abandon an unfinished utterance without disturbing pending ASR."""
        with self._gate:
            self._reset_capture()
            if self._deferred is not None:
                self._resume()

    def _reset_capture(self):
        self.capture_turn = 0
        self.hearing.clear()
        self.onset = self.candidate = self.echo_candidate = None

    def feed(self, samples, key):
        if self.streaming and not self.closed:
            self.worker.submit(self._feed, samples, key, self.capture_turn)

    def _feed(self, samples, key, turn=0):
        brain.set_turn(turn)
        if not self.streaming or self.closed:
            return
        try:
            if self.key != key:
                self.state = self.session.init_streaming(
                    language="English", chunk_size_sec=2
                )
                self.key = key
                self.consumed = 0
            with brain.span(
                "asr", "Recognize chunk", "vad>asr", model="Qwen3-ASR-1.7B",
                detail=f"{len(samples) / 16000:.2f} s · 16 kHz",
            ) as call:
                self.session.feed_audio(samples, self.state)
                call["output"] = "Stream updated"
            self.consumed += len(samples)
        except Exception:
            LOGGER.exception("Streaming ASR failed, switching to full utterances")
            self.state = None
            self.streaming = False
            brain.configure(streaming=False)

    def finish(self, samples, key):
        with self._gate:
            if self.closed or not self.listening.is_set():
                self._reset_capture()
                return
            self.pending.set()
            self.listening.clear()
            active = self.candidate or self.active
            playback = active or self.echo_candidate
            started = time.monotonic()
            turn = self.capture_turn or brain.new_turn()
            recent = active is None and (self.onset or started) < self.followup_until
            self._reset_capture()
        print(f"Transcribing {len(samples) / 16000:.2f}s of speech...", flush=True)
        self.worker.submit(
            self._finish,
            samples,
            key,
            active,
            playback,
            started,
            self.endpoint_delay,
            recent,
            turn,
        )

    def _finish(self, samples, key, active, playback, started, silence, recent, turn=0):
        brain.set_turn(turn)
        accepted = False
        try:
            links = ["vad>asr"]
            if brain.used_smart_turn(turn):
                links.append("turn>asr")
            with brain.span(
                "asr", "Transcribe speech", *links,
                model=COHERE_MODEL if self.asr == "cohere" else "Qwen3-ASR-1.7B",
                detail=f"{len(samples) / 16000:.2f} s · 16 kHz",
            ) as call:
                text = ""
                if self.streaming and self.state is not None and self.key == key:
                    try:
                        if self.consumed < len(samples):
                            self.session.feed_audio(samples[self.consumed :], self.state)
                        text = self.session.finish_streaming(self.state).text.strip()
                    except Exception:
                        LOGGER.exception(
                            "Could not finalize streaming ASR, retrying offline"
                        )
                if not text:
                    if self.session is None:
                        self.warmup()
                    text = self._transcribe(samples)
                call["output"] = f"{len(text)} characters"
            self.metric("asr_final", started)
            if self.closed:
                return
            if not text:
                print("ASR returned no words. Listening...", flush=True)
                return
            if self.debug_asr:
                print(f"ASR: {text}", flush=True)
            if playback is not None:
                text = remove_playback(text, playback)
                if not text:
                    if self.debug_asr:
                        print("Ignored matching speaker playback.", flush=True)
                    return
            # Keep clipped greetings out of the stricter playback path.
            if active is None and self.require_name:
                original = text
                text = repair_idle_greeting(text)
                if self.debug_asr and original != text:
                    print(f"Corrected greeting: {text}", flush=True)
            start = time.monotonic()
            with brain.span("intent", "Route speech", "asr>intent") as route:
                # The echo tail is a reference for matching, not a blackout. An
                # unmatched command can start as soon as playback has finished.
                retry = view_retry(text, self.last_playback) if recent else None
                followup = direct_request(text, allow_bare=True) if recent else None
                if retry:
                    text = retry
                    intent, mode, look = "chat", False, "current"
                elif followup:
                    intent, mode, look = "chat", False, followup
                elif active is None and not self.require_name:
                    intent, mode, look = self.classify(text, require_name=False)
                else:
                    intent, mode, look = self.classify(text)
                route["output"] = intent
            self.metric("classification", start)
            if self.closed:
                return
            if intent == "ignore":
                print("Speech ignored by intent classifier. Listening...", flush=True)
                return
            request = text, intent, mode, look, started - silence
            defer = False
            if active is not None:
                if self.echo is None or self.echo.failed:
                    print(
                        "Interruption ignored because echo cancellation is unavailable.",
                        flush=True,
                    )
                    return
                if intent == "chat" and not FULL_GREETING.match(text):
                    if not direct_request(text) or look in ("current", "none"):
                        print(
                            "Interruption ignored. Say 'Hey Minerva' first.", flush=True
                        )
                        return
                    defer = True
            with self._gate:
                if self.closed:
                    return
                if defer and self.active is active:
                    # Keep listening for stop or a replacement request. Only
                    # the latest direction should execute after the reply.
                    self._deferred = request
                    self._deferred_turn = turn
                    if self.debug_asr:
                        print("Queued direction after speech.", flush=True)
                    return
                if active is not None and self.active is active:
                    active.cancel()
                accepted = True
                self._publish(request)
        except Exception:
            LOGGER.exception("Could not process utterance")
        finally:
            self.state = self.key = None
            if not accepted:
                with self._gate:
                    self.pending.clear()
                    self._resume()

    def _publish(self, request):
        self.ready_turn = self._deferred_turn if request is self._deferred else brain.turn_id()
        self._deferred = None
        self.followup_until = 0.0
        self.pending.set()
        self.listening.clear()
        self.ready.put(request)

    def resume(self):
        with self._gate:
            self._resume()

    def _resume(self):
        if self.closed or self.pending.is_set():
            return
        if self.active is None and self._deferred is not None and self.onset is None:
            self._publish(self._deferred)
        elif self.active is None or (self.echo is not None and not self.echo.failed):
            self.listening.set()
        else:
            self.listening.clear()

    def disable_interruptions(self):
        with self._gate:
            self.echo.failed = True
            brain.configure(interrupt=False)
            if self.active is not None:
                self.listening.clear()

    def stop(self):
        """Close the capture gate before waiting for conversation workers."""
        with self._gate:
            self.closed = True
            self.listening.clear()
            self._deferred = None
            self._reset_capture()

    def close(self):
        self.stop()
        self.worker.shutdown(wait=True, cancel_futures=True)
