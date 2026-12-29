"""Local, opt-in spoken turns with synthetic input and an in-memory speaker."""

import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from queue import Queue
from threading import Thread
from unittest.mock import Mock

import numpy as np
from scipy.signal import resample_poly

import expressive_ai as app
from expressive_ai.listening import matches_playback
from expressive_ai.rerun.reachy_vad import create_vad, process_vad
from expressive_ai.voice import machine_pitch


@unittest.skipUnless(
    os.getenv("MINERVA_TEST_AUDIO") == "1" and os.getenv("MINERVA_TEST_OLLAMA") == "1",
    "requires cached local speech models, Apple Silicon and Ollama",
)
class SpokenTurns(unittest.TestCase):
    def test_spoken_requests_and_machine_voice_reply(self):
        from kokoro import KPipeline
        from ollama import Client

        asr = os.getenv("MINERVA_TEST_ASR", "qwen")
        self.assertIn(asr, ("qwen", "cohere"))
        model = os.getenv("MINERVA_TEST_MODEL", app.DEFAULT_LLM)
        client = self.enterContext(Client(host="http://127.0.0.1:11434", timeout=60))
        pool = self.enterContext(ThreadPoolExecutor(1))
        pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="mps")
        listener = app.Listener(
            partial(app.classify_request, model=model, chat=client.chat),
            Mock(),
            asr=asr,
            debug_asr=True,
        )
        self.addCleanup(listener.close)
        listener.worker.submit(listener.warmup).result(timeout=120)
        smart = app.SmartTurn()
        vad = create_vad(
            on_start=listener.begin,
            on_utterance=listener.finish,
            on_chunk=listener.feed if listener.streaming else None,
            smart_turn=lambda audio: pool.submit(smart, audio),
        )
        vad["accepting"] = listener.listening.is_set
        question = "Minerva, explain how a rainbow forms in two short sentences."
        for prompt, require_name, expected in (
            ("Hey Minerva, can you hear me?", True, ("chat", "none")),
            ("What color is my shirt?", True, None),
            ("Tell me a story about a bird.", False, ("chat", "none")),
            ("Describe what you see in detail.", False, ("chat", "current")),
            ("Turn your head to the right.", False, ("chat", "head_right")),
            ("Move even further.", False, ("chat", "continue_turn")),
            ("Hey Minerva, look up.", True, ("chat", "up")),
            ("Go to sleep.", True, ("sleep", "none")),
            ("Wake up.", True, ("wake", "none")),
            ("We should wake up.", True, None),
            ("Please stop speaking.", True, ("stop", "none")),
            (question, True, ("chat", "none")),
        ):
            with self.subTest(prompt=prompt):
                # Generate the user's voice before enabling the Machine pitch hook.
                audio = np.concatenate(
                    [
                        samples.detach().cpu().numpy()
                        for _, _, samples in pipeline(prompt, voice="af_heart", speed=1)
                    ]
                )
                samples = np.pad(
                    resample_poly(audio, 2, 3).astype(np.float32), (4096, 32000)
                )
                listener.require_name = require_name
                listener.resume()
                rec = Mock()
                start = time.time()
                for i in range(0, len(samples), 320):
                    process_vad(
                        vad, rec, samples[i : i + 320], 16000, start + i / 16000
                    )
                    if not listener.listening.is_set():
                        break
                listener.worker.submit(lambda: None).result(timeout=90)
                self.assertFalse(listener.hearing.is_set())
                if expected is None:
                    self.assertTrue(listener.ready.empty())
                else:
                    text, intent, _, look, _ = listener.ready.get_nowait()
                    listener.pending.clear()
                    self.assertEqual((intent, look), expected, text)
                    if prompt == question:
                        self.check_reply(listener, pipeline, client, model, text)

    def check_reply(self, listener, pipeline, client, model, text):
        pipeline.model.predictor.F0_proj.register_forward_hook(machine_pitch)
        mini = Mock()
        mini.media.get_output_audio_samplerate.return_value = 16000
        mini.media.get_output_channels.return_value = 2
        output = []
        mini.media.push_audio_sample.side_effect = lambda x: output.append(
            x[:, 0].copy()
        )
        speech = Queue()
        turn = app.Response(1, time.monotonic(), Mock())
        worker = Thread(
            target=app.speech_generator, args=(speech, mini, pipeline, 6, "machine")
        )
        worker.start()
        try:
            app.generate_response(
                client.chat,
                app.initial_messages(),
                {"role": "user", "content": text},
                False,
                turn,
                speech,
                Queue(),
                model=model,
            )
        finally:
            speech.put(app.Job(turn, None))
            speech.put(None)
            worker.join(90)
        self.assertFalse(worker.is_alive())
        self.assertGreaterEqual(turn.queued_sentences, 2)
        self.assertEqual(len(turn.delivered), turn.queued_sentences)
        audio = np.concatenate(output)
        self.assertTrue(np.isfinite(audio).all())
        self.assertLessEqual(np.abs(audio).max(), 1)
        heard = listener.worker.submit(
            listener._transcribe, np.pad(audio, (3200, 3200))
        ).result(timeout=30)
        self.assertTrue(matches_playback(heard, turn), (heard, turn.delivered))
