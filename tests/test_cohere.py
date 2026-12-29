import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from expressive_ai.listening import Listener


class CohereTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.load = Mock(return_value=self.model)
        self.mx = Mock()
        self.mx.get_active_memory.return_value = 1024**3
        self.mx.get_cache_memory.return_value = 0
        self.mx.get_peak_memory.return_value = 1024**3
        self.enterContext(
            patch.dict(
                "sys.modules",
                {
                    "mlx": SimpleNamespace(core=self.mx),
                    "mlx.core": self.mx,
                    "mlx_audio": SimpleNamespace(),
                    "mlx_audio.stt": SimpleNamespace(load=self.load),
                    "mlx_qwen3_asr": None,
                },
            )
        )
        self.listener = Listener(
            Mock(return_value=("chat", False, "none")), Mock(), asr="cohere"
        )
        self.addCleanup(self.listener.close)

    def test_quantized_only_one_pass_per_turn(self):
        self.model.generate.return_value.text = " Hey Minerva, can you hear me? "
        self.listener.worker.submit(self.listener.warmup).result(timeout=2)
        self.load.assert_called_once_with("nativ-community/cohere-transcribe-2.0-4bit")
        self.mx.set_cache_limit.assert_called_once_with(256 * 1024**2)
        self.assertFalse(self.listener.streaming)
        self.listener.resume()
        samples = np.arange(160000, dtype=np.float64)[::2] / 160000
        self.listener.feed(samples[:64000], 1)
        self.listener.finish(samples, 1)
        self.assertEqual(
            self.listener.ready.get(timeout=2)[0], "Hey Minerva, can you hear me?"
        )
        self.assertEqual(self.model.generate.call_count, 2)  # warmup and final audio
        audio = self.model.generate.call_args.args[0]
        self.assertTrue(audio.flags.c_contiguous)
        self.assertEqual(audio.dtype, np.float32)
        np.testing.assert_array_equal(audio, samples.astype(np.float32))
        self.assertEqual(
            self.model.generate.call_args.kwargs,
            {
                "sample_rate": 16000,
                "language": "en",
                "transcript_mode": "verbatim",
                "word_timestamps": False,
            },
        )
        self.model.init_streaming.assert_not_called()

    def test_load_failure_never_falls_back_to_full_precision_or_qwen(self):
        self.load.side_effect = OSError("model unavailable")
        with self.assertRaisesRegex(OSError, "model unavailable"):
            self.listener.warmup()
        self.load.assert_called_once_with("nativ-community/cohere-transcribe-2.0-4bit")
        self.assertIsNone(self.listener.session)
