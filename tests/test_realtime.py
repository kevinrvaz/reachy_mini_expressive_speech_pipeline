import json
import os
import time
import unittest
from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import expressive_ai as app
from expressive_ai.listening import Echo, Listener, matches_playback
from expressive_ai.playback import Job, Response, speech_generator, trim_padding
from expressive_ai.rerun.reachy_vad import create_vad, process_vad


def robot():
    mini = Mock()
    mini.media.get_input_audio_samplerate.return_value = 16000
    mini.media.get_output_audio_samplerate.return_value = 16000
    mini.media.get_output_channels.return_value = 2
    return mini


def response():
    return Response(1, time.monotonic(), Mock())


class EndpointTest(unittest.TestCase):
    def feed(self, scores, smart):
        utterances = []
        vad = create_vad(
            score=Mock(side_effect=scores),
            smart_turn=smart,
            on_utterance=lambda x, t: utterances.append(x),
        )
        process_vad(vad, Mock(), np.ones(512 * len(scores), np.float32), 16000, 0)
        return utterances

    def test_repeated_clock_corrections_do_not_erase_silence_or_drop_frames(self):
        # Simulate a 20 ms WebRTC stream re-anchored every six blocks.
        samples = np.linspace(0, 1, 48 * 512, dtype=np.float32)
        captures = []
        reset = Mock()
        vad = create_vad(
            score=Mock(side_effect=[0.9] + [0.1] * 47),
            reset=reset,
            on_utterance=lambda x, t: captures.append(x),
        )
        recording = Mock()
        for i, start in enumerate(range(0, len(samples), 320)):
            self.assertFalse(captures)
            process_vad(
                vad,
                recording,
                samples[start : start + 320],
                16000,
                100 + i * 0.02 + (i // 6) * 0.3,
            )
        reset.assert_called_once()
        self.assertEqual(len(captures), 1)
        np.testing.assert_array_equal(captures[0], samples)

    def test_pending_smart_turn_survives_reanchoring_but_not_resumed_speech(self):
        for confidence in [0.1, 0.9]:
            future = Future()
            captures = []
            vad = create_vad(
                score=Mock(side_effect=[0.9] * 10 + [0.1] * 8 + [confidence]),
                smart_turn=Mock(return_value=future),
                on_utterance=lambda x, t, captures=captures: captures.append(x),
            )
            process_vad(vad, Mock(), np.zeros(18 * 512, np.float32), 16000, 100)
            future.set_result(True)
            process_vad(vad, Mock(), np.zeros(512, np.float32), 16000, 101)
            self.assertEqual(len(captures), int(confidence < 0.35))

    def test_complete_at_first_eight_silent_frames(self):
        prediction = Future()
        prediction.set_result(True)
        smart = Mock(return_value=prediction)
        result = self.feed([0.9] * 10 + [0.1] * 8, smart)
        self.assertEqual(len(result[0]), 18 * 512)
        smart.assert_called_once()

    def test_short_greeting_keeps_lead_in_and_pause_after_hey(self):
        prediction = Future()
        prediction.set_result(True)
        smart, chunk, finish = Mock(return_value=prediction), Mock(), Mock()
        scores = [0.1] * 8 + [0.9] * 3 + [0.1] * 8 + [0.9] * 12 + [0.1] * 8
        audio = np.linspace(-1, 1, len(scores) * 512, dtype=np.float32)
        vad = create_vad(
            score=Mock(side_effect=scores),
            smart_turn=smart,
            on_chunk=chunk,
            on_utterance=finish,
        )
        process_vad(vad, Mock(), audio, 16000, 0)
        smart.assert_called_once()
        chunk.assert_not_called()
        finish.assert_called_once()
        np.testing.assert_array_equal(finish.call_args.args[0], audio)

    def test_streaming_starts_after_four_seconds_and_preserves_audio(self):
        chunk = Mock()
        vad = create_vad(score=lambda frame: 0.9, on_chunk=chunk)
        audio = np.linspace(-1, 1, 141 * 512, dtype=np.float32)
        process_vad(vad, Mock(), audio[: 124 * 512], 16000, 0)
        chunk.assert_not_called()
        process_vad(vad, Mock(), audio[124 * 512 :], 16000, 124 * 512 / 16000)
        self.assertEqual(chunk.call_count, 2)
        np.testing.assert_array_equal(
            np.concatenate([c.args[0] for c in chunk.call_args_list]), audio
        )

    def test_incomplete_and_stalled_predictions_wait_for_fallback(self):
        for completed in (True, False):
            prediction = Future()
            if completed:
                prediction.set_result(False)
            smart = Mock(return_value=prediction)
            result = self.feed([0.9] + [0.1] * 47, smart)
            self.assertEqual(len(result[0]), 48 * 512)
            smart.assert_called_once()

    def test_resume_invalidates_old_prediction(self):
        first, second = Future(), Future()
        second.set_result(False)
        smart = Mock(side_effect=[first, second])
        self.assertFalse(self.feed([0.9] * 10 + [0.1] * 10 + [0.9] + [0.1] * 10, smart))
        self.assertEqual(smart.call_count, 2)

    def test_failed_prediction_falls_back(self):
        with self.assertLogs(level="ERROR"):
            result = self.feed([0.9] + [0.1] * 47, Mock(side_effect=ValueError))
        self.assertEqual(len(result[0]), 48 * 512)


class InputTest(unittest.TestCase):
    def listener(self, text="Hey Minerva", intent="chat"):
        listener = Listener(Mock(return_value=(intent, False, "none")), Mock())
        self.addCleanup(listener.close)
        listener.session = Mock()
        listener.session.transcribe.return_value.text = text
        listener.session.finish_streaming.return_value.text = text
        listener.echo = SimpleNamespace(failed=False)
        listener.resume()
        return listener

    def test_hearing_only_signals_speech_outside_playback(self):
        listener = self.listener()
        listener.begin()
        self.assertTrue(listener.hearing.is_set())
        with patch.object(listener.worker, "submit"):
            listener.finish(np.zeros(16000), 1)
            self.assertFalse(listener.hearing.is_set())
            listener.pending.clear()
            listener.active = Response(1, 0, Mock())
            listener.active.delivered.append("Hello")
            listener.resume()
            listener.begin()
            self.assertFalse(listener.hearing.is_set())
            self.assertIs(listener.candidate, listener.active)
            listener.end_response()
            self.assertFalse(listener.hearing.is_set())
            listener.finish(np.zeros(16000), 2)
            listener.pending.clear()
            listener.resume()
            listener.begin()
            self.assertFalse(listener.hearing.is_set())
            self.assertIs(listener.echo_candidate, listener.last_playback)

    def test_standalone_minerva_greeting_does_not_require_llm_classification(self):
        with patch("ollama.chat") as chat:
            for text in [
                "Hey Minerva",
                "Hey, MINERVA!",
                "Hey Minerva. Hey, Minerva!",
                "Hi Minerva.",
                "Minerva, can you tell me what does your name stand for?",
            ]:
                self.assertEqual(app.classify_request(text), ("chat", False, "none"))
            chat.assert_not_called()
            chat.return_value.message.content = (
                '{"intent":"sleep","look":"none","reasoning":false}'
            )
            self.assertEqual(
                app.classify_request("Hey Minerva, go to sleep")[0], "sleep"
            )
            chat.assert_called_once()

    def test_reported_controls_and_questions_without_a_name_are_ignored(self):
        with patch("ollama.chat") as chat:
            chat.return_value.message.content = (
                '{"intent":"stop","reasoning":false,"look":"none"}'
            )
            self.assertEqual(
                app.classify_request("I told Minerva to stop.")[0], "ignore"
            )
            chat.return_value.message.content = (
                '{"intent":"chat","reasoning":false,"look":"current"}'
            )
            self.assertEqual(app.classify_request("Hey, what time is it?")[0], "ignore")

    def test_background_speech_cannot_bypass_the_name_check(self):
        with patch("ollama.chat") as chat:
            chat.return_value.message.content = (
                '{"intent":"chat","reasoning":false,"look":"right"}'
            )
            for text in (
                "What color is my shirt?",
                "What did Minerva say?",
                "Can you hear me?",
                "Hey John, look right.",
            ):
                self.assertEqual(app.classify_request(text), ("ignore", False, "none"))
            chat.assert_not_called()

    def test_controls_require_a_direct_request_and_matching_classifier_intent(self):
        for text, intent, accepted in [
            ("We should wake up.", "wake", False),
            ("Wake up, John.", "wake", False),
            ("Hey Minerva, don't wake up.", "wake", False),
            ('Minerva, say "go to sleep".', "sleep", False),
            ("Please go to sleep.", "wake", False),
            ("Minerva, please go to sleep for a while.", "sleep", True),
            ("Would you please wake up?", "wake", True),
            ("Stop speaking, please.", "stop", True),
        ]:
            with self.subTest(text=text), patch("ollama.chat") as chat:
                chat.return_value.message.content = json.dumps(
                    {"intent": intent, "look": "around", "reasoning": True}
                )
                for require_name in (True, False):
                    route = app.classify_request(text, require_name=require_name)
                    if accepted:
                        self.assertEqual(route, (intent, False, "none"))
                    else:
                        self.assertNotIn(route[0], ("stop", "sleep", "wake"))
                        self.assertEqual(route[2], "none")

    def test_no_wake_word_routes_bare_commands_after_followup_expires(self):
        with patch("ollama.chat") as chat:
            for text, expected in [
                ("Look right.", "right"),
                ("Move further.", "continue_turn"),
                ("Scan the room.", "around"),
                ("Show me a scared emotion.", "none"),
            ]:
                with self.subTest(text=text):
                    self.assertEqual(app.classify_request(text)[0], "ignore")
                    listener = self.listener(text)
                    listener.classify = app.classify_request
                    listener.require_name = False
                    listener.followup_until = time.monotonic() - 5
                    listener.begin()
                    listener.finish(np.zeros(16000), 1)
                    self.assertEqual(
                        listener.ready.get(timeout=2)[:4],
                        (text, "chat", False, expected),
                    )
            chat.assert_not_called()

    def test_no_wake_word_keeps_intent_vision_and_reasoning(self):
        with patch("ollama.chat") as chat:
            for text, intent, expected in [
                ("What color is my shirt?", "chat", ("chat", False, "current")),
                ("Hey, what time is it?", "chat", ("chat", False, "none")),
                ("Solve this puzzle.", "chat", ("chat", "low", "none")),
                ("Tell me a story.", "ignore", ("chat", False, "none")),
                ("Go to sleep.", "sleep", ("sleep", False, "none")),
                ("Wake up.", "wake", ("wake", False, "none")),
                ("Stop speaking.", "stop", ("stop", False, "none")),
            ]:
                with self.subTest(text=text):
                    chat.return_value.message.content = json.dumps(
                        {
                            "intent": intent,
                            "look": expected[2],
                            "reasoning": bool(expected[1]),
                        }
                    )
                    self.assertEqual(
                        app.classify_request(text, require_name=False), expected
                    )
                    rules, request = chat.call_args.kwargs["messages"]
                    self.assertIn("No name or greeting is required", rules["content"])
                    self.assertEqual(request["content"], text)

    def test_no_wake_word_keeps_strict_interruptions_and_echo_filter(self):
        for text, intent, interrupts in [
            ("Look right.", "chat", False),
            ("Tell me something.", "chat", False),
            ("Hello there, friend.", "chat", False),
            ("Hey Minerva, look right.", "chat", True),
            ("Stop speaking.", "stop", True),
        ]:
            with self.subTest(text=text):
                listener = self.listener(text, intent)
                listener.require_name = False
                turn = listener.active = response()
                turn.speaking_text = "Hello there, friend."
                listener.begin()
                listener.finish(np.zeros(16000), 1)
                listener.worker.submit(lambda: None).result(timeout=2)
                self.assertEqual(turn.cancelled.is_set(), interrupts)
                self.assertEqual(listener.ready.empty(), not interrupts)
                if text == turn.speaking_text:
                    listener.classify.assert_not_called()
                else:
                    listener.classify.assert_called_once_with(text)

    def test_idle_greeting_repair_is_specific(self):
        listener = self.listener("He Minerva.")
        listener.classify = app.classify_request
        with patch("ollama.chat") as chat:
            listener.finish(np.zeros(8000), 1)
            self.assertEqual(
                listener.ready.get(timeout=1)[:2], ("Hey Minerva.", "chat")
            )
            chat.assert_not_called()
        for text in ("Yes.", "Oh.", "In Norway.", "I said he Minerva."):
            listener = self.listener(text, "ignore")
            listener.finish(np.zeros(8000), 1)
            listener.worker.submit(lambda: None).result(timeout=1)
            listener.classify.assert_called_once_with(text)

    def test_logged_mic_checks_reach_chat_without_ollama_classification(self):
        for raw, expected in [
            ("Him and our can you hear me?", "Hey Minerva can you hear me?"),
            ("Hey, Norway! Can you hear me?", "Hey Minerva! Can you hear me?"),
            ("Hey Minerva, can you hear me?", "Hey Minerva, can you hear me?"),
        ]:
            with self.subTest(raw=raw), patch("ollama.chat") as chat:
                listener = self.listener(raw)
                listener.classify = app.classify_request
                listener.finish(np.zeros(35840), 1)
                self.assertEqual(listener.ready.get(timeout=1)[:2], (expected, "chat"))
                chat.assert_not_called()

    def test_clear_address_survives_model_rejection_without_inheriting_actions(self):
        with patch("ollama.chat") as chat:
            chat.return_value.message.content = (
                '{"intent":"ignore","look":"around","reasoning":true}'
            )
            for text in (
                "Hey, Minerva! Tell me about India.",
                "Minerva, do you feel angry?",
                "Minerva what does your name mean?",
            ):
                self.assertEqual(app.classify_request(text), ("chat", False, "none"))
            for text in (
                "Minerva looked towards the right.",
                "I said hey Minerva.",
                "In Norway.",
            ):
                self.assertEqual(app.classify_request(text), ("ignore", False, "none"))
            chat.return_value.message.content = "invalid"
            with self.assertLogs(level="WARNING"):
                self.assertEqual(
                    app.classify_request("Hey Minerva, tell a joke."),
                    ("chat", False, "none"),
                )

    def test_logged_clipped_names_only_repaired_when_idle(self):
        with patch("ollama.chat") as chat:
            chat.return_value.message.content = (
                '{"intent":"ignore","look":"none","reasoning":false}'
            )
            for raw in ("Him and Narva, look up.", "Here in Alpha, look up."):
                for playing in (True, False):
                    listener = self.listener(raw)
                    listener.classify = app.classify_request
                    if playing:
                        listener.active = response()
                    listener.begin()
                    listener.finish(np.zeros(16000), 1)
                    listener.worker.submit(lambda: None).result(timeout=1)
                    if playing:
                        self.assertTrue(listener.ready.empty())
                        self.assertFalse(listener.active.cancelled.is_set())
                    else:
                        self.assertEqual(
                            listener.ready.get_nowait()[1:4], ("chat", False, "up")
                        )

    def test_confirmed_interruption_survives_model_ignore(self):
        listener = self.listener("Hey Minerva, tell me more.")
        listener.classify = app.classify_request
        turn = listener.active = response()
        with patch("ollama.chat") as chat:
            chat.return_value.message.content = (
                '{"intent":"ignore","look":"none","reasoning":false}'
            )
            listener.begin()
            listener.finish(np.zeros(16000), 1)
            self.assertEqual(listener.ready.get(timeout=1)[1], "chat")
            self.assertTrue(turn.cancelled.is_set())

    def test_similar_unaddressed_phrases_are_unchanged(self):
        for raw in ["Him and our friends.", "Hey Norway is cold.", "Can you hear me?"]:
            listener = self.listener(raw, "ignore")
            listener.finish(np.zeros(16000), 1)
            listener.worker.submit(lambda: None).result(timeout=1)
            listener.classify.assert_called_once_with(raw)

    def test_playback_echo_filtered_only_during_response_or_tail(self):
        for phase in ("active", "tail", "later", "different"):
            with self.subTest(phase=phase):
                text = "Yes I can hear you clearly!"
                if phase == "different":
                    text += " Hey Minerva, next question."
                listener = self.listener(text, "ignore")
                turn = listener.active = response()
                turn.delivered.append("Yes, I can hear you clearly.")
                if phase != "active":
                    listener.end_response()
                if phase == "later":
                    listener.playback_tail_until = 0
                listener.begin()
                listener.finish(np.zeros(32000), 1)
                listener.worker.submit(lambda: None).result(timeout=1)
                self.assertEqual(
                    listener.classify.called, phase in ("later", "different")
                )
                self.assertTrue(listener.listening.is_set())
                self.assertFalse(turn.cancelled.is_set())

    def test_spelled_name_echo(self):
        turn = response()
        turn.delivered.extend(["Yes, I can hear you clearly.", "I am M.I.N.E.R.V.A."])
        self.assertTrue(
            matches_playback("Yes, I can hear you clearly. I am MINRVA.", turn)
        )
        self.assertFalse(matches_playback("Hey Minerva, look up.", turn))

    def test_no_wake_word_ignores_short_and_interrupted_echo_tails(self):
        for line, recognized in [
            ("Sure!", "Sure."),
            ("I'm looking to my right.", "I'm looking to my rent."),
            ("Here is the beginning of a story.", "Here is the beginning"),
        ]:
            with self.subTest(line=line):
                listener = self.listener(recognized)
                listener.require_name = False
                turn = listener.active = response()
                turn.speaking_text = line
                turn.cancel()
                listener.end_response()
                listener.begin()
                listener.finish(np.zeros(16000), 1)
                listener.worker.submit(lambda: None).result(timeout=2)
                listener.classify.assert_not_called()
                self.assertTrue(listener.ready.empty())
                self.assertEqual(listener.followup_until, 0)

    def test_confirmed_interruptions_survive_a_joined_speaker_prefix(self):
        for command, intent in [
            ("Hey Minerva, look right.", "chat"),
            ("Stop speaking.", "stop"),
        ]:
            listener = self.listener("Yes, I can hear you. " + command, intent)
            turn = listener.active = response()
            turn.speaking_text = "Yes, I can hear you."
            listener.begin()
            listener.finish(np.zeros(16000), 1)
            self.assertEqual(listener.ready.get(timeout=2)[:2], (command, intent))
            self.assertTrue(turn.cancelled.is_set())

    def test_robot_quoting_a_command_does_not_interrupt_itself(self):
        text = "To interrupt me, say this. Hey Minerva, look right."
        listener = self.listener(text)
        turn = listener.active = response()
        turn.speaking_text = text
        listener.begin()
        listener.finish(np.zeros(16000), 1)
        listener.worker.submit(lambda: None).result(timeout=2)
        self.assertFalse(turn.cancelled.is_set())
        listener.classify.assert_not_called()

    def test_fragment_and_multi_sentence_playback_echo(self):
        turn = response()
        turn.speaking_text = "I am Minerva, a robot developed by Kevin Rohan Vaz."
        self.assertTrue(matches_playback("I am Minerva.", turn))
        self.assertEqual(turn.delivered, [])
        turn.delivered.extend(
            [
                turn.speaking_text,
                "I have my own vision through my eyes and my ability to listen through my ears.",
            ]
        )
        turn.speaking_text = "I process information I receive from both sources to understand your requests."
        echo = "By Kevin Roenigas, I have my own vision through my eyes, and my ability to listen through my ears. I process information I receive from both sources to understand your request."
        self.assertTrue(matches_playback(echo, turn))
        self.assertFalse(matches_playback("Hey Minerva, " + echo, turn))
        self.assertFalse(matches_playback(echo + " Stop speaking.", turn))

    def test_short_playback_fragments_and_direct_interruptions(self):
        turn = response()
        turn.speaking_text = "Reasoning, Vision, and Assistance. I can look up. Say Hey Minerva or wake up."
        self.assertTrue(matches_playback("vision and a", turn))
        self.assertTrue(matches_playback("Look up.", turn))
        self.assertFalse(matches_playback("Hey Minerva.", turn))
        self.assertFalse(matches_playback("Wake up.", turn))
        self.assertFalse(matches_playback("Vision and a stop.", turn))

    def test_exact_short_spoken_commands_cannot_trigger_a_self_reply(self):
        for text in ("Minerva.", "Hey Minerva!", "Stop.", "Wake up.", "Stop speaking."):
            with self.subTest(text=text):
                listener = self.listener(text)
                turn = listener.active = response()
                turn.speaking_text = text
                listener.begin()
                listener.finish(np.ones(8000, np.float32), 1)
                listener.worker.submit(lambda: None).result(timeout=1)
                listener.classify.assert_not_called()
                self.assertFalse(turn.cancelled.is_set())
                self.assertTrue(listener.listening.is_set())
                turn.delivered.extend([text, "More on that later."])
                turn.speaking_text = "A different sentence."
                self.assertFalse(matches_playback(text, turn))

    def test_stop_after_one_complete_sentence_does_not_reopen_followups(self):
        listener = self.listener("Stop speaking.", "stop")
        turn = listener.active = response()
        turn.delivered.append("First line.")
        turn.speaking_text = "Second line."
        listener.begin()
        listener.finish(np.ones(8000, np.float32), 1)
        self.assertEqual(listener.ready.get(timeout=1)[1], "stop")
        listener.end_response()
        self.assertIs(listener.last_playback, turn)
        self.assertEqual(listener.followup_until, 0)

    def test_isolated_name_while_idle_skips_classifier_model(self):
        listener = self.listener("Minerva.")
        listener.classify = app.classify_request
        with patch("ollama.chat") as chat:
            listener.finish(np.zeros(16000), 1)
            self.assertEqual(listener.ready.get(timeout=1)[:2], ("Hey Minerva", "chat"))
            chat.assert_not_called()
        self.assertEqual(
            listener.session.transcribe.call_args.kwargs, {"language": "English"}
        )

    def test_idle_microphone_bypasses_echo_filter(self):
        echo = Echo(robot().media)
        block = np.ones((320, 2), np.float32)
        start = time.monotonic()
        self.assertIs(echo.capture(block, start + echo.offset)[0], block)
        echo.render(block[:, 0], start)
        self.assertIs(echo.capture(block, start + echo.offset + 0.6)[0], block)

    def test_debug_shows_ignored_transcript_only_when_enabled(self):
        for debug in [False, True]:
            listener = self.listener("Background conversation", "ignore")
            listener.debug_asr = debug
            with patch("builtins.print") as output:
                listener.finish(np.zeros(8000), 1)
                listener.worker.submit(lambda: None).result(timeout=1)
            self.assertEqual(
                "Background conversation" in str(output.call_args_list), debug
            )
            self.assertTrue(listener.listening.is_set())

    def test_streaming_only_feeds_the_unsent_tail_once(self):
        listener = self.listener()
        audio = np.arange(20000, dtype=np.float32)
        listener.feed(audio[:8192], 42)
        listener.feed(audio[8192:16384], 42)
        listener.finish(audio, 42)
        self.assertEqual(listener.ready.get(timeout=1)[0], "Hey Minerva")
        actual = [c.args[0] for c in listener.session.feed_audio.call_args_list]
        np.testing.assert_array_equal(np.concatenate(actual), audio)
        listener.session.init_streaming.assert_called_once_with(
            language="English", chunk_size_sec=2
        )
        listener.session.transcribe.assert_not_called()
        listener.classify.assert_called_once()

    def test_bad_stream_falls_back_to_whole_utterance(self):
        listener = self.listener()
        audio = np.zeros(16000, np.float32)
        listener.session.feed_audio.side_effect = RuntimeError("stream failed")
        with self.assertLogs(level="ERROR"):
            listener.feed(audio[:8192], 42)
            listener.finish(audio, 42)
            listener.ready.get(timeout=1)
        listener.session.transcribe.assert_called_once_with(audio, language="English")

    def test_only_confirmed_address_or_control_interrupts(self):
        for text, intent, accepted in [
            ("Hey Miranda", "chat", False),
            ("Hey, Norway! Can you hear me?", "chat", False),
            ("Him and our can you hear me?", "chat", False),
            ("He Minerva.", "chat", False),
            ("Minerva.", "chat", False),
            ("Hey, MINERVA!", "chat", True),
            ("Hey Minerva", "ignore", False),
            ("stop speaking", "stop", True),
            ("go to sleep", "sleep", True),
            ("wake up", "wake", True),
        ]:
            with self.subTest(text=text, intent=intent):
                listener = self.listener(text, intent)
                active = listener.active = response()
                listener.begin()
                listener.finish(np.zeros(8000), 1)
                listener.worker.submit(lambda: None).result(timeout=1)
                self.assertEqual(active.cancelled.is_set(), accepted)
                self.assertEqual(listener.ready.empty(), not accepted)
                self.assertEqual(listener.listening.is_set(), not accepted)

    def test_failed_echo_disables_barge_in_until_turn_ends(self):
        listener = self.listener()
        listener.listening.clear()
        listener.active = response()
        listener.echo.failed = True
        listener.resume()
        self.assertFalse(listener.listening.is_set())
        listener.active = None
        listener.resume()
        self.assertTrue(listener.listening.is_set())

    def test_shutdown_while_recognition_is_busy_drops_late_request(self):
        listener = self.listener()
        started, release = Event(), Event()

        def classify(text):
            started.set()
            release.wait(2)
            return "chat", False, "left"

        listener.classify = classify
        listener.begin()
        listener.finish(np.ones(16000), 1)
        try:
            self.assertTrue(started.wait(1))
            listener.stop()
        finally:
            release.set()
        listener.worker.submit(lambda: None).result(timeout=1)
        self.assertFalse(listener.listening.is_set())
        self.assertFalse(listener.hearing.is_set())
        self.assertTrue(listener.ready.empty())

    def test_replacement_turn_waits_for_pending_echo_at_playback_end(self):
        listener = self.listener()
        listener.classify = app.classify_request
        turn = response()
        turn.speaking_text = "I can hear you."
        listener.start_response(turn)
        for n, text in enumerate(("Minerva, turn right.", "Minerva, turn left.")):
            listener.session.transcribe.return_value.text = text
            listener.begin()
            listener.finish(np.ones(8000), n)
            listener.worker.submit(lambda: None).result(timeout=1)
            self.assertTrue(listener.listening.is_set())
            self.assertTrue(listener.ready.empty())
        listener.begin()
        listener.end_response()
        self.assertTrue(listener.ready.empty())
        listener.session.transcribe.return_value.text = turn.speaking_text
        listener.finish(np.ones(8000), 3)
        self.assertEqual(listener.ready.get(timeout=1)[3], "left")
        self.assertTrue(listener.ready.empty())
        self.assertFalse(listener.listening.is_set())

    def test_native_echo_canceller_attenuates_delayed_speaker_signal(self):
        echo = Echo(robot().media)
        start = time.monotonic()
        signal = np.random.default_rng(13).normal(0, 0.08, 16000 * 4).astype(np.float32)
        mic = np.roll(signal, 1600) * 0.4
        output = []
        for i in range(0, len(signal), 320):
            t = start + i / 16000
            echo.render(signal[i : i + 320], t)
            cleaned, _ = echo.capture(mic[i : i + 320], t + echo.offset)
            output.append(cleaned)
        self.assertLess(np.std(np.concatenate(output)[32000:]), 0.3 * np.std(mic))


class PlaybackTest(unittest.TestCase):
    def test_warmup_primes_the_actual_prompt_without_a_user_turn(self):
        pipeline, chat = Mock(return_value=[]), Mock()
        with patch.object(app, "datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 24, 9, 30)
            app.warmup(pipeline, "machine", chat, model=app.NEMOTRON)
            self.assertEqual(chat.call_args.kwargs["messages"], app.initial_messages())
        self.assertEqual(chat.call_args.kwargs["options"]["num_predict"], 1)
        self.assertIs(chat.call_args.kwargs["think"], False)
        pipeline.assert_called_once_with("Hello.", voice="af_heart", speed=0.9)

    def test_system_clock_refreshes_across_midnight_without_changing_history(self):
        zone = timezone(timedelta(hours=5, minutes=30), "IST")
        before = datetime(2026, 12, 31, 23, 59, 59, tzinfo=zone)
        chat = Mock(return_value=[])
        user = {"role": "user", "content": "What time is it?"}
        with patch.object(app, "datetime") as clock:
            clock.now.return_value.astimezone.return_value = before
            messages = app.initial_messages()
            original = messages[0]["content"]
            self.assertIn(
                "Thursday, December 31, 2026 at 11:59:59 PM IST (UTC+05:30)", original
            )
            app.generate_response(
                chat, messages, user, False, response(), Queue(), Queue()
            )
            app.remember_reply(messages, user["content"], ["Almost midnight."])
            clock.now.return_value.astimezone.return_value = before + timedelta(
                seconds=2
            )
            app.generate_response(
                chat, messages, user, False, response(), Queue(), Queue()
            )

        first, second = (call.kwargs["messages"] for call in chat.call_args_list)
        self.assertEqual(first[0]["content"], original)
        self.assertEqual(messages[0]["content"], original)
        self.assertEqual(second[0]["role"], "system")
        self.assertEqual(second[0]["content"].count(app.LOCAL_TIME_LABEL), 1)
        self.assertIn(
            "Friday, January 01, 2027 at 12:00:01 AM IST (UTC+05:30)",
            second[0]["content"],
        )
        self.assertNotIn("December 31, 2026", second[0]["content"])
        self.assertEqual(second[1:], [*messages[1:], user])

    def test_name_is_pronounced_without_changing_transcript(self):
        queue, turn = Queue(), response()
        text = "I am M.I.N.E.R.V.A."
        pipeline = Mock(return_value=[(None, None, np.full(480, 0.1, np.float32))])
        for item in (Job(turn, text), Job(turn, None), None):
            queue.put(item)
        speech_generator(queue, robot(), pipeline, voice_effect="machine")
        self.assertEqual(pipeline.call_args.args[0], "I am Minerva.")
        self.assertEqual(turn.delivered, [text])

    def test_padding_keeps_internal_pause_and_short_tail(self):
        a = np.zeros(24000, np.float32)
        a[4800:7200] = 0.2
        a[12000:14400] = 0.1
        np.testing.assert_array_equal(trim_padding(a), a[3600:16800])
        np.testing.assert_array_equal(trim_padding(a[:900]), a[:900])

    def test_synthesis_overlaps_playback_and_preserves_tail(self):
        mini, turn, queue = robot(), response(), Queue()
        second = Event()
        overlapped = []

        def pipeline(text, **kwargs):
            if text == "second":
                second.set()
            yield None, None, np.ones(2401, np.float32) * 0.2

        def push(data):
            overlapped.append(second.wait(1))

        mini.media.push_audio_sample.side_effect = push
        for value in ["first", "second", None]:
            queue.put(Job(turn, value))
        queue.put(None)
        speech_generator(queue, mini, pipeline)
        self.assertTrue(all(overlapped))
        self.assertEqual(turn.delivered, ["first", "second"])
        sizes = [len(c.args[0]) for c in mini.media.push_audio_sample.call_args_list]
        self.assertEqual(sizes, [320] * 5 + [1] + [320] * 5 + [1])
        mini.media.start_playing.assert_called_once()
        mini.media.stop_playing.assert_called_once()

    def test_cancel_flushes_during_inference_and_drops_stale_work(self):
        mini, turn, queue = robot(), response(), Queue()
        blocked, release, flushed = Event(), Event(), Event()
        mini.media.audio.clear_player.side_effect = flushed.set

        def pipeline(text, **kwargs):
            if text == "second":
                blocked.set()
                release.wait(2)
            yield None, None, np.ones(24000, np.float32) * 0.2

        for value in ["first", "second", "stale", None]:
            queue.put(Job(turn, value))
        queue.put(None)
        worker = Thread(target=speech_generator, args=(queue, mini, pipeline))
        worker.start()
        try:
            self.assertTrue(blocked.wait(1))
            deadline = time.monotonic() + 1
            while (
                not mini.media.push_audio_sample.called and time.monotonic() < deadline
            ):
                time.sleep(0.001)
            turn.cancel()
            self.assertTrue(flushed.wait(0.25))
        finally:
            release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(turn.delivered, [])
        self.assertLess(mini.media.push_audio_sample.call_count, 50)
        mini.media.audio.clear_player.assert_called_once()

    def test_confirmed_interrupt_preserves_only_completed_sentences(self):
        mini, turn, queue = robot(), response(), Queue()
        listener = Listener(lambda text: ("stop", False, "none"), Mock())
        self.addCleanup(listener.close)
        listener.echo = turn.echo = Echo(mini.media)
        listener.active = turn
        listener.session = Mock()
        listener.session.transcribe.return_value.text = "stop speaking"
        listener.resume()

        def on_audio(block):
            if (
                turn.delivered
                and listener.listening.is_set()
                and not turn.cancelled.is_set()
            ):
                listener.begin()
                listener.finish(np.ones(8000, np.float32), 2)

        mini.media.push_audio_sample.side_effect = on_audio

        def pipeline(text, **kwargs):
            yield None, None, np.ones(2400 if text == "one" else 24000, np.float32)

        for item in ("one", "two", "three", None):
            queue.put(Job(turn, item))
        queue.put(None)
        speech_generator(queue, mini, pipeline)
        self.assertEqual(turn.delivered, ["one"])
        mini.media.audio.clear_player.assert_called_once()
        self.assertEqual(listener.ready.get(timeout=1)[1], "stop")

    def test_cancelled_stream_closes_and_never_dispatches_late_tokens(self):
        turn, speech, moves = response(), Queue(), Queue()
        closed = Event()

        def stream(**kwargs):
            try:
                yield SimpleNamespace(
                    message=SimpleNamespace(
                        content="<sentence>First</sentence><sentence>Interrupted",
                        thinking=None,
                    )
                )
                turn.cancel()
                yield SimpleNamespace(
                    message=SimpleNamespace(
                        content="<sentence>Late</sentence><emotion>yes1</emotion>",
                        thinking=None,
                    )
                )
            finally:
                closed.set()

        app.generate_response(stream, [], {}, False, turn, speech, moves)
        self.assertTrue(closed.is_set())
        self.assertEqual(speech.get_nowait().value, "First")
        self.assertTrue(speech.empty() and moves.empty())

    @unittest.skipUnless(
        os.getenv("MINERVA_TEST_OLLAMA") == "1", "requires local Ollama"
    )
    def test_live_multi_sentence_answer(self):
        from ollama import Client

        client = Client(host="http://127.0.0.1:11434", timeout=90)
        self.addCleanup(client.close)

        def chat(**kwargs):
            kwargs.setdefault("options", {"temperature": 0})
            return client.chat(**kwargs)

        speech = Queue()
        app.generate_response(
            chat,
            app.initial_messages(),
            {"role": "user", "content": "Explain how rainbows form in five sentences."},
            False,
            response(),
            speech,
            Queue(),
            model=os.getenv("MINERVA_TEST_MODEL", app.DEFAULT_LLM),
        )
        self.assertEqual(speech.qsize(), 5)

    def test_stream_delivers_mixed_sentence_formats_in_order(self):
        turn, speech, moves = response(), Queue(), Queue()

        def stream(**kwargs):
            for chunk in (
                "<sentence>First.</sentence>",
                "Here is more.<emotion>yes1</emotion><sentence>Next.</sentence><sentence>Last.</sent",
            ):
                for char in chunk:
                    yield SimpleNamespace(
                        message=SimpleNamespace(content=char, thinking=None)
                    )
                if chunk.endswith("</sentence>"):
                    self.assertEqual(speech.qsize(), 1)

        app.generate_response(stream, [], {}, False, turn, speech, moves)
        self.assertEqual(moves.get_nowait().value, "yes1")
        self.assertTrue(moves.empty())
        speech.put(Job(turn, None))
        speech.put(None)

        def pipeline(text, **kwargs):
            yield None, None, np.full(480, 0.1, np.float32)

        speech_generator(speech, robot(), pipeline)
        self.assertEqual(turn.queued_sentences, 4)
        self.assertEqual(turn.delivered, ["First.", "Here is more.", "Next.", "Last."])

    def test_stream_skips_private_text_and_incomplete_controls(self):
        speech, moves = Queue(), Queue()
        tail = app.dispatch_buffer(
            "<think><emotion>yes1</emotion><sentence>Private.</sentence>", speech, moves
        )
        tail = app.dispatch_buffer(
            tail + '</think>Answer.<motion>{"yaw": 5', speech, moves
        )
        app.dispatch_buffer(tail, speech, moves, final=True)
        self.assertEqual(speech.get_nowait(), "Answer.")
        self.assertTrue(speech.empty() and moves.empty())

    def test_pose_survives_trailing_emotion_and_speech_continues(self):
        turn, speech, moves = response(), Queue(), Queue()
        app.dispatch_buffer('<adjust>{"head":{"x":4}}</adjust>', speech, moves, turn)
        app.dispatch_buffer(
            "<emotion>curious1</emotion><sentence>Still here.</sentence>",
            speech,
            moves,
            turn,
        )
        self.assertEqual(moves.get_nowait().value.value, {"x": 4})
        self.assertTrue(moves.empty())
        self.assertEqual(speech.get_nowait().value, "Still here.")

    def test_plain_ending_after_tagged_speech(self):
        speech, moves = Queue(), Queue()
        tail = app.dispatch_buffer("<sentence>First.</sentence>Second.", speech, moves)
        app.dispatch_buffer(tail, speech, moves, final=True)
        self.assertEqual(
            [speech.get_nowait(), speech.get_nowait()], ["First.", "Second."]
        )

    def test_untagged_prose_streams_before_the_last_token(self):
        speech, moves = Queue(), Queue()
        turn = response()

        def chat(**_):
            for chunk in ("Dr. K measured 3.", "14 metres. Next", " sentence."):
                yield SimpleNamespace(
                    message=SimpleNamespace(content=chunk, thinking=None)
                )
                if chunk.endswith("Next"):
                    self.assertEqual(
                        speech.get_nowait().value, "Dr. K measured 3.14 metres."
                    )

        app.generate_response(chat, [], {}, False, turn, speech, moves)
        self.assertEqual(speech.get_nowait().value, "Next sentence.")
        self.assertTrue(speech.empty())

    def test_code_and_nested_thoughts_never_emit_actions_or_hidden_text(self):
        hidden = '<motion>{"body_yaw":20}</motion><sentence>Private.</sentence>'
        for example in [
            f"<think><think>inner</think>{hidden}</think>",
            f'<analysis type="reasoning"><thinking>inner</thinking>{hidden}</analysis>',
            f"```xml\n{hidden}\n```",
            f"`{hidden}`",
        ]:
            with self.subTest(example=example):
                speech, moves = Queue(), Queue()
                tail = ""
                for char in example + "<sentence>Done.</sentence>":
                    tail = app.dispatch_buffer(tail + char, speech, moves)
                app.dispatch_buffer(tail, speech, moves, final=True)
                self.assertTrue(moves.empty())
                self.assertEqual(speech.get_nowait(), "Done.")
                self.assertTrue(speech.empty())

    def test_history_trims_whole_pairs_and_skips_undelivered_turns(self):
        messages = app.initial_messages()
        system = messages[0]
        app.remember_reply(messages, "interrupted", [])
        self.assertEqual(messages, [system])
        for i in range(60):
            app.remember_reply(messages, f"question {i}", ["x" * 1200, "Done."])
        self.assertIs(messages[0], system)
        self.assertLessEqual(sum(len(m["content"]) for m in messages[1:]), 48000)
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(messages[-2]["content"], "question 59")
        self.assertTrue(messages[-1]["content"].endswith("<sentence>Done.</sentence>"))

    def test_audio_error_does_not_strand_next_response(self):
        first, second = response(), response()
        second.generation = 2
        mini, queue = robot(), Queue()
        mini.media.push_audio_sample.side_effect = [RuntimeError("Failed"), None]
        pipeline = Mock(return_value=[(None, None, np.ones(240, np.float32))])
        for turn in [first, second]:
            queue.put(Job(turn, "Hello"))
            queue.put(Job(turn, None))
        queue.put(None)
        with self.assertLogs(level="ERROR"):
            speech_generator(queue, mini, pipeline)
        self.assertTrue(first.cancelled.is_set())
        self.assertEqual(first.delivered, [])
        self.assertEqual(second.delivered, ["Hello"])

    def test_retry_before_first_audio_never_sends_invalid_samples(self):
        valid = [(None, None, np.full(240, 0.1, np.float32))]
        for failed in (
            [],
            [(None, None, np.zeros(240))],
            [(None, None, np.full(240, np.nan))],
            RuntimeError("TTS"),
        ):
            with self.subTest(failed=type(failed).__name__):
                mini, turn, queue = robot(), response(), Queue()
                pipeline = Mock(side_effect=[failed, valid])
                for value in ("Hello.", None):
                    queue.put(Job(turn, value))
                queue.put(None)
                with self.assertLogs("expressive_ai.playback", level="WARNING"):
                    speech_generator(queue, mini, pipeline)
                self.assertEqual(turn.delivered, ["Hello."])
                self.assertEqual(pipeline.call_count, 2)
                mini.media.push_audio_sample.assert_called_once()
                self.assertTrue(
                    np.isfinite(mini.media.push_audio_sample.call_args.args[0]).all()
                )

    def test_partial_synthesis_is_never_repeated_or_marked_complete(self):
        mini, turn, queue = robot(), response(), Queue()
        requests = []

        def pipeline(text, **kwargs):
            requests.append(text)
            yield None, None, np.full(240, 0.1, np.float32)
            if text == "First":
                raise RuntimeError("second chunk failed")

        for value in ("First", "Second", None):
            queue.put(Job(turn, value))
        queue.put(None)
        with self.assertLogs("expressive_ai.playback", level="ERROR"):
            speech_generator(queue, mini, pipeline)
        self.assertEqual(requests, ["First", "Second"])
        self.assertEqual(turn.delivered, ["Second"])
        self.assertEqual(mini.media.push_audio_sample.call_count, 2)

    def test_recorded_gesture_never_evaluates_exclusive_endpoint(self):
        from reachy_mini.motion.recorded_move import RecordedMove

        frames = [
            {"head": np.eye(4).tolist(), "antennas": [0, 0], "body_yaw": yaw}
            for yaw in (0.0, 0.25)
        ]
        move = RecordedMove(
            {"description": "test", "time": [0.0, 0.025], "set_target_data": frames}
        )
        mini, queue, emotions = robot(), Queue(), Mock()
        emotions.list_moves.return_value = ["understanding2"]
        emotions.get.return_value = move
        queue.put(Job(response(), "understanding2"))
        queue.put(None)
        with (
            patch.object(app.time, "monotonic", side_effect=[10.0, 10.04]),
            self.assertNoLogs("expressive_ai", level="ERROR"),
        ):
            app.movement_generator(queue, mini, emotions, Event())
        mini.set_target.assert_called_once()
        self.assertAlmostEqual(mini.set_target.call_args.kwargs["body_yaw"], 0.25)

    def test_cancelled_motion_never_plays(self):
        turn = response()
        turn.cancel()
        mini, queue, emotions = robot(), Queue(), Mock()
        emotions.list_moves.return_value = ["yes1"]
        queue.put(Job(turn, "yes1"))
        queue.put(None)
        app.movement_generator(queue, mini, emotions, Event())
        emotions.get.assert_not_called()
