"""Exercise the startup race using the SDK's GStreamer buffer writer."""

from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from reachy_mini.media.audio_base import AudioBase, Gst

from expressive_ai.playback import Response, Speaker, play_blocks


def make_media():
    audio = SimpleNamespace(
        _audio_send_ready=True,
        _appsrc=None,
        _appsrc_pts=-1,
        SAMPLE_RATE=16000,
        GAP_RESET_NS=200_000_000,
    )
    audio._push_appsrc_buffer = lambda data: AudioBase._push_appsrc_buffer(audio, data)
    media = Mock(audio=audio)
    media.get_output_audio_samplerate.return_value = 16000
    media.get_output_channels.return_value = 2
    return media


class SpeakerTest(TestCase):
    def test_real_sdk_sender_late_start_and_first_sentence(self):
        Gst.init(None)
        pipeline = Gst.parse_launch(
            "appsrc name=source format=time is-live=true caps=audio/x-raw,format=F32LE,rate=16000,channels=2,layout=interleaved ! appsink name=sink sync=false async=false"
        )
        self.addCleanup(pipeline.set_state, Gst.State.NULL)
        pipeline.set_state(Gst.State.PLAYING)
        sink = pipeline.get_by_name("sink")
        media = make_media()
        pcm = Queue()
        turns = [Response(i, 0, Mock()) for i in range(2)]
        frames = []
        for i, turn in enumerate(turns):
            block = np.full((320, 2), 0.15 + i / 10, np.float32)
            frames.append(block)
            pcm.put((turn, 16000, block, "Hi"))
            pcm.put((turn, 16000, "Hi", None))
            pcm.put((turn, 0, None, None))
        pcm.put(None)
        player = Thread(target=play_blocks, args=(pcm, media))
        player.start()
        self.assertFalse(turns[0].cancelled.wait(0.06))
        media.start_playing.assert_not_called()
        media.audio._appsrc = pipeline.get_by_name("source")
        player.join(2)
        self.assertFalse(player.is_alive())
        for expected in [np.zeros((3200, 2), np.float32), *frames]:
            sample = sink.emit("try-pull-sample", 100_000_000)
            self.assertIsNotNone(sample)
            buf = sample.get_buffer()
            actual = np.frombuffer(buf.extract_dup(0, buf.get_size()), dtype=np.float32)
            np.testing.assert_array_equal(actual, expected.flatten())
        for turn in turns:
            self.assertEqual(turn.delivered, ["Hi"])
            turn.metric.assert_called_once_with("first_audio", turn.started)

    def test_unready_timeout_and_cancel(self):
        speaker = Speaker(make_media())
        cancel = Event()
        with self.assertRaises(TimeoutError):
            speaker.wait_ready(cancel, timeout=0)
        cancel.set()
        self.assertFalse(speaker.wait_ready(cancel))

    def test_rejected_first_block_is_not_delivered(self):
        media = make_media()
        media.audio._appsrc = Mock()
        media.audio._push_appsrc_buffer = Mock(
            side_effect=[Gst.FlowReturn.OK, Gst.FlowReturn.FLUSHING]
        )
        turn = Response(1, 0, Mock())
        pcm = Queue()
        pcm.put((turn, 16000, np.ones((320, 2), np.float32), "Hello"))
        pcm.put((turn, 16000, "Hello", None))
        pcm.put((turn, 0, None, None))
        pcm.put(None)
        with self.assertLogs("expressive_ai.playback", level="ERROR"):
            play_blocks(pcm, media)
        self.assertTrue(turn.cancelled.is_set())
        self.assertFalse(turn.delivered)
        self.assertFalse(turn.speaking_text)
        self.assertNotIn("first_audio", [c.args[0] for c in turn.metric.call_args_list])
