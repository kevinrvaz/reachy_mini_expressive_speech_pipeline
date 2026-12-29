import unittest
from queue import Queue
from unittest.mock import Mock, patch

import numpy as np

from expressive_ai import Job, Response, speech_generator
from expressive_ai.voice import RATE, glados_voice, machine_pitch


class VoiceTest(unittest.TestCase):
    def test_machine_pitch_preserves_unvoiced_frames_and_flattens_vowels(self):
        import torch
        pitch = torch.tensor([[[-1., 0., 60., 100., 150., 250.]]])
        layer = torch.nn.Identity()
        layer.register_forward_hook(machine_pitch)
        expected = torch.tensor([[[-1., 0., 60., 137.5, 175., 175.]]])
        torch.testing.assert_close(layer(pitch), expected)

    def test_machine_uses_slower_synthesis_without_waveform_effects(self):
        samples = np.linspace(-0.2, 0.2, RATE, dtype=np.float32)
        pipeline = Mock(return_value=[(None, None, samples)])
        mini = Mock()
        mini.media.get_output_audio_samplerate.return_value = RATE
        mini.media.get_output_channels.return_value = 1
        queue = Queue()
        response = Response(1, 0, Mock())
        queue.put(Job(response, "Speak clearly"))
        queue.put(Job(response, None))
        queue.put(None)
        with patch("expressive_ai.time.sleep"):
            speech_generator(queue, mini, pipeline, voice_effect="machine")
        pipeline.assert_called_once_with("Speak clearly", voice="af_heart", speed=0.9)
        output = np.concatenate([call.args[0] for call in mini.media.push_audio_sample.call_args_list])
        np.testing.assert_array_equal(output[:, 0], samples)

    def test_vocoder_shifts_voiced_tone_and_preserves_length(self):
        t = np.arange(RATE + 37) / RATE
        samples = (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
        output = glados_voice(samples)
        self.assertEqual(output.dtype, np.float32)
        self.assertEqual(output.shape, samples.shape)
        self.assertAlmostEqual(np.linalg.norm(output) / np.linalg.norm(samples), 1, places=4)
        spectrum = np.abs(np.fft.rfft(output[:RATE]))
        self.assertEqual(spectrum.argmax(), 220)

    def test_machine_classic_holds_pitch_and_suppresses_source_tone(self):
        for pitch in (200, 270):
            samples = np.sin(2 * np.pi * pitch * np.arange(RATE) / RATE).astype(np.float32)
            output = glados_voice(samples, monotone=True)
            spectrum = np.abs(np.fft.rfft(output))
            # The speech envelope can emphasize the second harmonic.
            self.assertIn(spectrum.argmax(), (175, 350))
            self.assertLess(spectrum[pitch], 0.05 * spectrum[175])

    def test_machine_classic_preserves_upper_band_without_modulation(self):
        t = np.arange(RATE) / RATE
        samples = 0.2 * np.sin(2 * np.pi * 200 * t) + 0.05 * np.sin(2 * np.pi * 4100 * t)
        output = glados_voice(samples.astype(np.float32), monotone=True)
        spectrum = np.abs(np.fft.rfft(output))
        self.assertGreater(spectrum[4100], 0.1 * spectrum[175])
        for tone in (175, 4100):
            self.assertLess(max(spectrum[tone - 37], spectrum[tone + 37]), 0.02 * spectrum[tone])

    def test_machine_classic_leaves_unvoiced_noise_unpitched(self):
        samples = np.random.default_rng(123).normal(0, 0.04, RATE).astype(np.float32)
        output = glados_voice(samples, monotone=True)
        np.testing.assert_allclose(output, samples, atol=1e-6)

    def test_silence_and_short_buffers(self):
        for size in (0, 300, 1200, 4001):
            samples = np.zeros(size, dtype=np.float32)
            np.testing.assert_array_equal(glados_voice(samples), samples)

    def test_effect_with_resampling_and_speech_gain(self):
        samples = np.sin(2 * np.pi * 200 * np.arange(RATE) / RATE).astype(np.float32)
        mini = Mock()
        mini.media.get_output_audio_samplerate.return_value = 48000
        mini.media.get_output_channels.return_value = 2
        queue = Queue()
        response = Response(1, 0, Mock())
        queue.put(Job(response, "Test"))
        queue.put(Job(response, None))
        queue.put(None)
        pipeline = Mock(return_value=[(None, None, samples)])
        with patch("expressive_ai.time.sleep") as sleep:
            speech_generator(queue, mini, pipeline, gain_db=6, voice_effect="glados")
        output = np.concatenate([call.args[0] for call in mini.media.push_audio_sample.call_args_list])
        self.assertEqual(output.shape, (48000, 2))
        np.testing.assert_array_equal(output[:, 0], output[:, 1])
        self.assertLessEqual(np.max(np.abs(output)), 1)
        self.assertEqual(np.abs(np.fft.rfft(output[:, 0])).argmax(), 220)
        sleep.assert_not_called()
