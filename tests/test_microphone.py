import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from expressive_ai.microphone import LocalMicrophone
from expressive_ai.rerun.reachy_audio import stream_audio


class LocalInputTests(unittest.TestCase):
    def test_device_stall_recovers_but_digital_silence_is_valid_pcm(self):
        mic = LocalMicrophone.__new__(LocalMicrophone)
        mic.gst = SimpleNamespace(MSECOND=1)
        mic._last_sample = None
        mic._read = Mock(side_effect=[None, np.zeros(320), None, None])
        with patch("expressive_ai.microphone.time.monotonic", side_effect=[0, 4, 6, 9]):
            self.assertIsNone(mic.get_audio_sample())
            np.testing.assert_array_equal(mic.get_audio_sample(), 0)
            self.assertIsNone(mic.get_audio_sample())
            with self.assertRaises(TimeoutError):
                mic.get_audio_sample()

    def test_local_capture_bypasses_robot_and_closes_pipeline(self):
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        launch = Gst.parse_launch

        def tone(description):
            # Only replace the device. Exercise real conversion, resampling
            # and delivery to the dashboard without microphone permission.
            return launch(
                "audiotestsrc is-live=true samplesperbuffer=960 ! "
                "audio/x-raw,rate=48000,channels=2 ! " + description.split(" ! ", 1)[1]
            )

        stop = Event()
        captured = []

        def receive(data, rate, timestamp):
            captured.append((data, rate))
            stop.set()

        with (
            patch.object(Gst, "parse_launch", side_effect=tone),
            LocalMicrophone() as mic,
        ):
            mic.restart()
            stream_audio(
                SimpleNamespace(),
                Mock(),
                stop=stop,
                microphone=mic,
                on_samples=receive,
            )
        samples, rate = captured[0]
        self.assertEqual(rate, 16000)
        self.assertEqual(samples.shape[1], 1)
        self.assertGreater(np.std(samples), 0.1)
        self.assertEqual(mic.pipeline.get_state(0).state, Gst.State.NULL)
