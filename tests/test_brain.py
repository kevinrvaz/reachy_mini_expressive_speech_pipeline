"""Hardware-free live feed tests. No model or robot services are contacted."""

import json
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from http.client import HTTPConnection
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import numpy as np

import expressive_ai as app
from expressive_ai import brain
from expressive_ai.body import Attention
from expressive_ai.rerun import dashboard
from expressive_ai.rerun.reachy_vad import create_vad, process_vad


class FeedTests(unittest.TestCase):
    def setUp(self):
        self.feed = brain.Feed({})
        self.enterContext(patch.object(brain, "_current", self.feed))
        brain.set_turn(brain.new_turn())

    def test_concurrent_spans_cancel_and_slow_clients(self):
        turn = brain.turn_id()
        brain.accept("Hello", "chat", "none")
        brain.update_turn(turn, reply="One.", delivered="One.")
        brain.update_turn(turn, reply="Two.")
        response = app.Response(1, 0, dashboard.Latency())
        with (
            brain.span("llm", "Reply", "intent>llm", model="gemma4:e4b"),
            brain.span("tts", "Voice", "llm>tts"),
        ):
            for i in range(65):
                brain.mark("motion", "Action", output=str(i))
                brain.mark("yunet", "Find faces", "camera>yunet", background=True)
            before = self.feed.snapshot()
            self.assertEqual(len(before["operations"]), 35)
            self.assertEqual(
                [o["node"] for o in before["operations"][-2:]], ["llm", "tts"]
            )
            response.cancel()
            brain.update_turn(turn, status="complete")
        current = self.feed.snapshot()
        self.assertEqual(current["turn"]["status"], "cancelled")
        self.assertEqual(current["turn"]["reply"], "One. Two.")
        self.assertEqual(current["turn"]["delivered"], "One.")
        self.assertEqual(before["turn"]["status"], "processing")
        self.assertFalse(any(o["status"] == "running" for o in current["operations"]))
        brain.set_turn(brain.new_turn())
        brain.accept("Another", "chat", "none")
        brain.update_turn(turn, reply="Late sentence", status="failed")
        self.assertNotIn("Late sentence", json.dumps(self.feed.snapshot()))

    def test_ignored_input_leaves_the_accepted_timings_intact(self):
        brain.metric("asr_final", 210)
        brain.accept("Hello", "chat", "none")
        accepted = brain.turn_id()
        brain.metric("first_audio", 670)
        brain.set_turn(brain.new_turn())
        brain.metric("asr_final", 80)
        self.assertEqual(self.feed.snapshot()["metrics"]["asr_final"]["ms"], 210)
        brain.accept("Follow up", "chat", "none")
        data = self.feed.snapshot()
        self.assertEqual(data["recent"][0]["id"], accepted)
        self.assertEqual(data["metrics"]["asr_final"]["ms"], 80)
        self.assertNotIn("first_audio", data["metrics"])
        for i in range(10):
            brain.set_turn(brain.new_turn())
            brain.accept(str(i), "chat", "none")
        self.assertEqual(len(self.feed.snapshot()["recent"]), 3)

    def test_diagnostic_audio_in_text_mode_does_not_light_voice_nodes(self):
        brain.configure(mic="typed")
        vad = create_vad(score=lambda frame: 0.9)
        process_vad(vad, None, np.zeros(512, np.float32), 16000, 1)
        self.assertTrue(vad["active"])
        self.assertNotIn("mic", self.feed.snapshot()["sensors"])

    def test_exceptions_are_not_telemetry(self):
        with (
            self.assertRaises(ValueError),
            brain.span("llm", "Reply", model="gemma4:e4b"),
        ):
            raise ValueError("private model exception")
        data = self.feed.snapshot()
        self.assertEqual(data["operations"][0]["status"], "failed")
        self.assertNotIn("private model exception", json.dumps(data))

    def test_voice_capture_redacts_unaccepted_words_and_correlates_asr(self):
        words = iter(["private ignored speech", "Hey Minerva, hello"])

        def classify(text, **kwargs):
            return ("ignore" if text.startswith("private") else "chat", False, "none")

        listener = app.Listener(classify, dashboard.Latency(), streaming=False)
        self.addCleanup(listener.close)
        listener.session = SimpleNamespace(
            transcribe=lambda *a, **kw: SimpleNamespace(text=next(words))
        )
        listener.resume()
        vad = create_vad(
            score=lambda frame: float(frame[0] > 0),
            on_start=listener.begin,
            on_utterance=listener.finish,
            silence_seconds=0.02,
        )
        with patch("expressive_ai.rerun.reachy_vad.log_audio_segment") as wav:
            for t in range(2):
                process_vad(vad, None, np.full(512, 0.125, np.float32), 16000, t)
                mic = self.feed.snapshot()["sensors"]["mic"]
                self.assertTrue(mic["active"])
                self.assertAlmostEqual(mic["level"], 0.125)
                process_vad(vad, None, np.zeros(512, np.float32), 16000, t + 0.032)
                listener.worker.submit(lambda: None).result(timeout=2)
                data = self.feed.snapshot()
                self.assertFalse(data["turn"])
                self.assertNotIn("private ignored speech", json.dumps(data))
                self.assertNotIn("Hey Minerva", json.dumps(data))
            wav.assert_not_called()
        prompt, intent, _, look, _ = listener.ready.get(timeout=1)
        brain.set_turn(listener.ready_turn)
        brain.accept(prompt, intent, look)
        data = self.feed.snapshot()
        self.assertEqual(data["turn"]["request"], "Hey Minerva, hello")
        for name in ("asr_final", "classification", "endpoint"):
            self.assertEqual(data["metrics"][name]["turn"], data["turn"]["id"])
        self.assertNotIn("private ignored speech", json.dumps(data))

    def test_no_rerun_retains_camera_and_voice_without_recording(self):
        samples = np.zeros((512, 1), np.float32)
        frame = np.zeros((12, 18, 3), np.uint8)
        scored, captured = Event(), Event()

        def audio(mini, recording, *, on_samples, **kwargs):
            self.assertIsNone(recording)
            on_samples(samples, 16000, 100)
            scored.set()

        def camera(mini, recording, *, on_frame, **kwargs):
            self.assertIsNone(recording)
            on_frame(frame, 100)
            captured.set()

        with (
            patch.object(dashboard.rr, "RecordingStream") as record,
            patch.object(dashboard, "stream_camera", camera),
            patch.object(dashboard, "stream_audio", audio),
            patch.object(dashboard, "capture_motors"),
            dashboard.live_dashboard(
                None, spawn=False, vad=create_vad(score=lambda f: 0.1)
            ) as read,
        ):
            self.assertTrue(scored.wait(1) and captured.wait(1))
            self.assertEqual(read().shape, frame.shape)
            record.assert_not_called()
        sensors = self.feed.snapshot()["sensors"]
        self.assertEqual(sensors["mic"]["probability"], 0.1)
        self.assertEqual(sensors["camera"]["width"], 18)

    def test_pose_units_antenna_order_and_background_face_count(self):
        stop = Event()

        def pose():
            stop.set()
            head = np.eye(4)
            head[:3, 3] = [0.01, -0.005, 0]
            return head

        mini = SimpleNamespace(
            get_current_head_pose=pose,
            get_current_joint_positions=lambda: (
                np.radians([12, 1, 2, 3, 4, 5, 6]),
                np.radians([-20, 15]),
            ),
        )
        dashboard.capture_motors(mini, None, stop)
        detector = SimpleNamespace(
            detect=lambda f: (None, np.array([[10, 20, 30, 40]]))
        )
        Attention().observe(np.zeros((192, 320, 3), np.uint8), detector, 0)
        data = self.feed.snapshot()
        robot = data["sensors"]["robot"]
        self.assertEqual(robot["joints"], [12, 1, 2, 3, 4, 5, 6, -20, 15])
        self.assertEqual(
            robot["pose"],
            {
                "body": 12,
                "yaw": -12,
                "pitch": 0,
                "roll": 0,
                "x": 10,
                "y": -5,
                "z": 0,
                "right": -20,
                "left": 15,
            },
        )
        call = data["operations"][-1]
        self.assertTrue(call["background"])
        self.assertIn("yunet>autonomy", call["links"])
        self.assertEqual(call["output"], "1 face")
        json.dumps(data, allow_nan=False)


class ViewerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "index.html").write_text("Minerva")
        self.root = root
        self.enterContext(patch.dict("os.environ", {"MINERVA_BRAIN_DIST": str(root)}))

    def test_loopback_frames_authorization_and_shutdown(self):
        with brain.serve({}, launch=False) as url:
            parts = urlsplit(url)
            self.assertEqual(parts.hostname, "127.0.0.1")

            def get(path, **headers):
                client = HTTPConnection(parts.hostname, parts.port, timeout=2)
                self.addCleanup(client.close)
                client.request("GET", path, headers=headers)
                response = client.getresponse()
                self.addCleanup(response.close)
                return response

            def read_event(response):
                self.assertTrue(response.readline().startswith(b"id: "))
                line = response.readline()
                self.assertEqual(response.readline(), b"\n")
                return json.loads(line.removeprefix(b"data: "))

            path = "/api/v1/events?" + parts.query
            self.assertEqual(get("/").read(), b"Minerva")
            self.assertEqual(get("/api/v1/events").status, 403)
            self.assertEqual(get("/api/v1/events?live=wrong").status, 403)
            self.assertEqual(get(path, Host="example.com").status, 403)
            self.assertEqual(get(path, Origin="https://example.com").status, 403)
            stream = get(path, Origin="http://" + parts.netloc)
            self.assertEqual(stream.getheader("Content-Type"), "text/event-stream")
            self.assertEqual(stream.getheader("Cache-Control"), "no-store")
            first = read_event(stream)
            self.assertEqual(first["version"], 1)
            self.assertEqual(first["phase"], "loading")
            brain.set_turn(brain.new_turn())
            brain.accept("Hello there", "chat", "none")
            brain.phase("running")
            for _ in range(5):
                frame = read_event(stream)
                if frame["phase"] == "running":
                    break
            self.assertEqual(frame["turn"]["request"], "Hello there")
            self.assertGreater(frame["seq"], first["seq"])
            second = get(path)
            self.assertEqual(read_event(second)["session"], first["session"])
        self.assertFalse(brain.enabled())
        self.assertEqual(read_event(stream)["phase"], "stopped")

    def test_unavailable_viewer_leaves_the_assistant_running(self):
        with (
            patch.dict(
                "os.environ", {"MINERVA_BRAIN_DIST": str(self.root / "missing")}
            ),
            patch.object(app, "_run") as run,
            self.assertLogs(brain.LOG, level="WARNING"),
        ):
            app.main(["--brain"])
        run.assert_called_once()
        self.assertFalse(brain.enabled())

    def test_independent_flags_and_browser_launch(self):
        for flags in ([], ["--brain"], ["--rerun"], ["--brain", "--rerun"]):
            with self.subTest(flags=flags), ExitStack() as stack:
                opened = Event()
                launch = stack.enter_context(
                    patch.object(
                        brain.webbrowser,
                        "open_new_tab",
                        side_effect=lambda url, event=opened: event.set() or True,
                    )
                )
                modules = {
                    "kokoro": SimpleNamespace(KPipeline=lambda **kw: object()),
                    "ollama": SimpleNamespace(
                        Client=lambda **kw: nullcontext(SimpleNamespace(chat=Mock()))
                    ),
                    "reachy_mini": SimpleNamespace(
                        ReachyMini=lambda **kw: nullcontext(
                            SimpleNamespace(media=SimpleNamespace())
                        )
                    ),
                    "reachy_mini.utils": SimpleNamespace(create_head_pose=Mock()),
                }
                stack.enter_context(patch.dict("sys.modules", modules))
                stack.enter_context(patch.object(app, "warmup"))
                stack.enter_context(patch("builtins.print"))
                dashboard_context = stack.enter_context(
                    patch.object(app, "live_dashboard", return_value=nullcontext(None))
                )

                def prompt(*args, event=opened, enabled="--brain" in flags):
                    if enabled:
                        self.assertTrue(event.wait(1))
                        self.assertEqual(
                            brain._current.snapshot()["config"]["mic"], "typed"
                        )
                    raise EOFError

                stack.enter_context(patch("builtins.input", prompt))
                app.main([*flags, "--no-emotions", "--no-autonomy", "--text"])
                self.assertEqual(launch.call_count, int("--brain" in flags))
                self.assertEqual(
                    dashboard_context.call_args.kwargs["spawn"], "--rerun" in flags
                )
                self.assertFalse(brain.enabled())

    def test_typed_conversation_through_classifier_synthesis_playback_and_memory(self):
        frame = np.zeros((8, 8, 3), np.uint8)
        media = SimpleNamespace(
            get_output_audio_samplerate=lambda: 24000,
            get_output_channels=lambda: 1,
            start_playing=Mock(),
            stop_playing=Mock(),
            push_audio_sample=Mock(),
        )

        def chat(**kw):
            if kw["stream"]:
                self.assertIn("images", kw["messages"][-1])
                return iter(
                    [
                        SimpleNamespace(
                            message=SimpleNamespace(
                                thinking="private thoughts",
                                content="<think>hidden text</think><sentence>A cup.</sentence>",
                            )
                        )
                    ]
                )
            return SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {"intent": "chat", "reasoning": False, "look": "current"}
                    )
                )
            )

        def pipeline(text, **kw):
            yield None, None, np.full(800, 0.05, dtype=np.float32)

        modules = {
            "kokoro": SimpleNamespace(KPipeline=lambda **kw: pipeline),
            "ollama": SimpleNamespace(
                Client=lambda **kw: nullcontext(SimpleNamespace(chat=chat))
            ),
            "reachy_mini": SimpleNamespace(
                ReachyMini=lambda **kw: nullcontext(SimpleNamespace(media=media))
            ),
            "reachy_mini.utils": SimpleNamespace(create_head_pose=Mock()),
        }
        snapshots = []

        def prompt(*args):
            if not snapshots:
                snapshots.append(brain._current.snapshot())
                return "Which object is on the table?"
            snapshots.append(brain._current.snapshot())
            raise EOFError

        with (
            patch.object(brain.webbrowser, "open_new_tab", return_value=True),
            patch.dict("sys.modules", modules),
            patch("builtins.input", prompt),
            patch("builtins.print"),
            patch.object(app, "warmup"),
            patch.object(
                app, "live_dashboard", return_value=nullcontext(lambda **kw: frame)
            ),
        ):
            app.main(["--text", "--brain", "--no-autonomy", "--no-emotions"])
        data = snapshots[-1]
        self.assertEqual(data["phase"], "running")
        self.assertEqual(data["turn"]["status"], "complete")
        self.assertEqual(data["turn"]["reply"], "A cup.")
        self.assertEqual(data["turn"]["delivered"], "A cup.")
        events = {o["node"]: o for o in data["operations"]}
        self.assertEqual(
            set(events), {"intent", "llm", "camera", "tts", "speaker", "memory"}
        )
        self.assertIn("vision>llm", events["llm"]["links"])
        self.assertIn("camera>vision", events["llm"]["links"])
        self.assertEqual(events["tts"]["input"], "A cup.")
        self.assertTrue(
            any(
                o["model"] == "gemma4:e4b" and o["node"] == "intent"
                for o in data["operations"]
            )
        )
        for operation in data["operations"]:
            self.assertEqual(operation["status"], "complete")
            self.assertEqual(operation["turn"], data["turn"]["id"])
        for metric in ("classification", "first_token", "first_audio", "tts_compute"):
            self.assertEqual(data["metrics"][metric]["turn"], data["turn"]["id"])
        body = json.dumps(data)
        for secret in (
            "hidden text",
            "private thoughts",
            "/9j/",
            "system",
            "<sentence>",
        ):
            self.assertNotIn(secret, body)
        media.push_audio_sample.assert_called()
        self.assertFalse(brain.enabled())
