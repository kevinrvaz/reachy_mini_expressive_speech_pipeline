"""Exercise actual capture and VAD workers with synthetic local inputs."""

from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from expressive_ai.listening import Listener
from expressive_ai.rerun.dashboard import live_dashboard
from expressive_ai.rerun.reachy_vad import create_vad


class CaptureRecovery(TestCase):
    def setUp(self):
        self.listener = Listener(Mock(return_value=("ignore", False, "none")), Mock())
        self.addCleanup(self.listener.close)
        self.listener.resume()
        self.listener.session = Mock()
        self.listener.session.transcribe.return_value.text = "Test"
        self.vad = create_vad(score=lambda x: x[0], silence_seconds=0.1)
        self.enterContext(patch("expressive_ai.rerun.dashboard.capture_motors"))
        self.enterContext(patch("expressive_ai.rerun.dashboard.stream_camera"))

    def start(self, mic):
        return self.enterContext(
            live_dashboard(
                SimpleNamespace(),
                spawn=False,
                listener=self.listener,
                listening=self.listener.listening,
                microphone=mic,
                vad=self.vad,
            )
        )

    def test_microphone_recovers_without_splicing_partial_speech(self):
        mic = Mock()
        mic.get_input_audio_samplerate.return_value = 16000
        mic.get_input_channels.return_value = 1
        first = np.full(512, 0.75, np.float32)
        second = np.r_[np.ones(512, np.float32), np.zeros(512 * 4, np.float32)]
        reads = iter([first, OSError("unplugged"), second])

        def read():
            block = next(reads, None)
            if isinstance(block, Exception):
                raise block
            return block

        mic.get_audio_sample.side_effect = read
        recognized = Event()

        def classify(_):
            recognized.set()
            return "ignore", False, "none"

        self.listener.classify.side_effect = classify
        with self.assertLogs("expressive_ai.rerun.dashboard", level="ERROR"):
            self.start(mic)
            self.assertTrue(recognized.wait(3))
        mic.restart.assert_called_once()
        self.listener.session.transcribe.assert_called_once()
        np.testing.assert_array_equal(
            self.listener.session.transcribe.call_args.args[0], second
        )
        self.assertFalse(self.listener.hearing.is_set())

    def test_no_pcm_stops_indicator_and_discards_the_unfinished_command(self):
        blocks = iter([np.ones(512, np.float32)])
        mic = SimpleNamespace(
            get_input_audio_samplerate=lambda: 16000,
            get_input_channels=lambda: 1,
            get_audio_sample=lambda: next(blocks, None),
        )
        discarded = Event()
        discard = self.listener.discard_capture

        def notify():
            discard()
            discarded.set()

        self.listener.discard_capture = notify
        self.start(mic)
        self.assertTrue(self.listener.hearing.wait(1))
        self.assertTrue(discarded.wait(3))
        self.assertFalse(self.listener.hearing.is_set())
        self.assertTrue(self.listener.listening.is_set())
        self.assertFalse(self.vad["active"])
        self.listener.session.transcribe.assert_not_called()

    def test_camera_read_failure_invalidates_the_frame_until_capture_recovers(self):
        started, resume, ready = Event(), Event(), Event()
        frames = iter([1, 2])

        def camera(*args, on_frame, stop):
            frame = next(frames)
            if frame == 2:
                started.set()
                resume.wait(2)
            on_frame(np.full((4, 4, 3), frame, np.uint8), 1)
            if frame == 1:
                raise OSError("camera lost")
            ready.set()
            stop.wait(2)

        with (
            patch("expressive_ai.rerun.dashboard.stream_audio"),
            patch("expressive_ai.rerun.dashboard.stream_camera", side_effect=camera),
            self.assertLogs("expressive_ai.rerun.dashboard", level="ERROR"),
        ):
            get_frame = self.start(None)
            self.assertTrue(started.wait(2))
            self.assertIsNone(get_frame())
            resume.set()
            self.assertTrue(ready.wait(1))
            np.testing.assert_array_equal(get_frame(), 2)
