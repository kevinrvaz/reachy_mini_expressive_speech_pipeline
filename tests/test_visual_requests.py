"""Regression cases for deciding when to attach the current camera frame."""

import os
import time
import unittest
from queue import Queue
from unittest.mock import Mock, patch

import cv2
import numpy as np

import expressive_ai as app
from expressive_ai.listening import repair_idle_greeting


class VisualRequests(unittest.TestCase):
    def test_explicit_view_requests_do_not_depend_on_model_routing(self):
        with patch("ollama.chat") as chat:
            for text in (
                "Describe what you see in detail.",
                "Can you describe what you see in detail?",
                "Please describe in detail what you see.",
                "Tell me what you can see right now.",
                "What do you see in front of you?",
                "What is in your field of view?",
                "What am I holding?",
                "Describe your surroundings.",
            ):
                with self.subTest(text=text):
                    expected = ("chat", False, "current")
                    self.assertEqual(app.classify_request("Minerva, " + text), expected)
                    self.assertEqual(app.classify_request(text, typed=True), expected)
                    self.assertEqual(app.classify_request(text)[0], "ignore")
            chat.assert_not_called()

    def test_current_view_does_not_swallow_other_requests(self):
        for text in (
            "Don't describe what you see.",
            'Repeat "what can you see?"',
            "Can you see what I mean?",
            "What do you see in the future?",
            "What do you see on your left?",
            "Look up and describe what you see.",
        ):
            self.assertIsNone(app.direct_request("Minerva, " + text), text)
        self.assertEqual(
            app.direct_request("Minerva, scan the room and describe what you see."),
            "around",
        )

    def test_clipped_name_repair_requires_a_specific_visual_request(self):
        self.assertEqual(
            repair_idle_greeting("In herva describe what you see in detail."),
            "Hey Minerva, describe what you see in detail.",
        )
        for text in (
            "In herva turn right.",
            "In herva go to sleep.",
            "Game in Urban.",
            "Him and her father.",
        ):
            self.assertEqual(repair_idle_greeting(text), text)

    def recent_turn(self, text, prompt=None):
        listener = app.Listener(app.classify_request, Mock(), asr="cohere")
        self.addCleanup(listener.close)
        listener.session = Mock()
        listener.session.generate.return_value.text = text
        turn = listener.active = app.Response(1, 0, Mock(), view_prompt=prompt)
        turn.delivered.append(
            "I couldn't see anything." if prompt else "I'm looking to my right."
        )
        listener.end_response()
        return listener

    def submit(self, listener):
        listener.begin()
        listener.finish(np.zeros(16000, np.float32), 1)
        listener.worker.submit(lambda: None).result(timeout=2)

    def test_camera_retry_reuses_question_only_after_a_recent_view(self):
        prompt = "Minerva, describe what you see in detail."
        for previous, expired in ((prompt, False), (None, False), (prompt, True)):
            with self.subTest(previous=previous, expired=expired):
                listener = self.recent_turn("Can you try again?", previous)
                listener.classify = Mock(return_value=("ignore", False, "none"))
                if expired:
                    listener.followup_until = time.monotonic() - 1
                self.submit(listener)
                if previous and not expired:
                    self.assertEqual(
                        listener.ready.get_nowait()[:4],
                        (prompt, "chat", False, "current"),
                    )
                    listener.classify.assert_not_called()
                else:
                    self.assertTrue(listener.ready.empty())

    def test_echo_tail_filters_playback_but_accepts_a_distinct_followup(self):
        with patch("ollama.chat") as chat:
            listener = self.recent_turn("I'm looking to my right.")
            self.submit(listener)
            self.assertTrue(listener.ready.empty())
            listener.session.generate.return_value.text = (
                "Move further towards your right."
            )
            self.submit(listener)
            self.assertEqual(
                listener.ready.get_nowait()[1:4], ("chat", False, "more_right")
            )
            chat.assert_not_called()

    def test_followup_window_uses_speech_onset(self):
        listener = self.recent_turn("Move further towards your right.")
        listener.begin()
        # Recognition can finish after the 12-second cutoff.
        listener.onset -= 2
        listener.followup_until = time.monotonic() - 1
        listener.finish(np.zeros(16000, np.float32), 1)
        self.assertEqual(listener.ready.get(timeout=2)[3], "more_right")

    def test_current_view_retries_capture_again_without_stale_fallback(self):
        camera = Mock(
            side_effect=[
                RuntimeError("offline"),
                np.full((20, 20, 3), 255, np.uint8),
                np.zeros((20, 20, 3), np.uint8),
            ]
        )
        with self.assertLogs(level="WARNING"):
            missing = app.current_view_message(None, "What do you see?", camera)
        self.assertNotIn("images", missing)
        self.assertIn("No live view", missing["content"])
        first, second = [
            app.current_view_message(None, "What do you see?", camera) for _ in range(2)
        ]
        self.assertNotEqual(first["images"], second["images"])
        self.assertEqual(camera.call_count, 3)
        boundaries = [call.kwargs["after"] for call in camera.call_args_list]
        self.assertGreater(boundaries[2], boundaries[1])

    @unittest.skipUnless(
        os.getenv("MINERVA_TEST_OLLAMA") == "1", "requires local Ollama"
    )
    def test_classifier_selects_images_for_indirect_questions(self):
        from ollama import Client

        client = self.enterContext(Client(host="http://127.0.0.1:11434", timeout=90))
        model = os.getenv("MINERVA_TEST_MODEL", app.DEFAULT_LLM)
        for question, look in (
            ("What color is the object I'm holding?", "current"),
            ("How many fingers am I holding up?", "current"),
            ("Can you read the text on this paper?", "current"),
            ("How many fingers does a human have?", "none"),
            ("Can you see what I mean?", "none"),
            ("What is on your right?", "right"),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    app.classify_request(
                        "Hey Minerva, " + question, model=model, chat=client.chat
                    ),
                    ("chat", False, look),
                )

    @unittest.skipUnless(
        os.getenv("MINERVA_TEST_OLLAMA") == "1", "requires local Ollama"
    )
    def test_local_model_describes_current_frame_after_previous_refusal(self):
        from ollama import Client

        model = os.getenv("MINERVA_TEST_MODEL", app.DEFAULT_LLM)
        client = Client(host="http://127.0.0.1:11434", timeout=90)
        self.addCleanup(client.close)

        def chat(**kwargs):
            kwargs.setdefault("options", {"temperature": 0})
            return client.chat(**kwargs)

        frame = np.full((384, 640, 3), 255, np.uint8)
        cv2.circle(frame, (165, 180), 105, (255, 0, 0), -1)
        cv2.rectangle(frame, (345, 100), (500, 255), (0, 180, 0), -1)
        messages = app.initial_messages() + [
            {"role": "user", "content": "Minerva, describe what you see in detail."},
            {
                "role": "assistant",
                "content": "<sentence>I cannot describe my surroundings because no camera images were provided in this request.</sentence>",
            },
        ]
        prompt = "Minerva, can you describe what you see in detail?"
        self.assertEqual(
            app.classify_request(prompt, model=model, chat=client.chat),
            ("chat", False, "current"),
        )
        msg = app.current_view_message(None, prompt, lambda *, after: frame)
        speech = Queue()
        app.generate_response(
            chat,
            messages,
            msg,
            False,
            app.Response(1, 0, Mock()),
            speech,
            Queue(),
            model=model,
        )
        answer = " ".join(job.value for job in speech.queue).lower()
        for detail in ("blue", "green", "circle"):
            self.assertIn(detail, answer)
        self.assertTrue(all("images" not in message for message in messages))
