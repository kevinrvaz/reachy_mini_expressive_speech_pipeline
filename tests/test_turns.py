import math
import time
from queue import Queue
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

import expressive_ai as app
from expressive_ai.connection import ControlUnavailable, MotionControl


class TurnTest(TestCase):
    def setUp(self):
        self.mini = Mock()
        self.mini.client._is_alive = True
        self.control = MotionControl(self.mini)
        self.camera = Mock()
        self.held = Event()
        self.text = "Minerva, look towards your right."

    def turn(self):
        return app.execute_look(
            self.control, self.text, self.camera, "right", self.held
        )

    def test_direct_turn_after_reconnect_is_sent_once(self):
        with patch("ollama.chat") as model:
            self.assertEqual(app.classify_request(self.text), ("chat", False, "right"))
            model.assert_not_called()
        self.control.offline.set()

        def reconnect(_):
            self.mini.goto_target.assert_not_called()
            self.control.offline.clear()
            return False

        from reachy_mini.utils import create_head_pose

        self.mini.get_current_head_pose.return_value = create_head_pose(yaw=-45)
        self.mini.get_current_joint_positions.return_value = ([-math.pi / 4], [0, 0])
        with patch.object(self.control.stop, "wait", side_effect=reconnect):
            _, reply = self.turn()
        self.assertIn("right", reply)
        self.assertTrue(self.held.is_set())
        self.mini.goto_target.assert_called_once()
        self.assertAlmostEqual(
            self.mini.goto_target.call_args.kwargs["body_yaw"], -math.pi / 4
        )
        self.camera.assert_not_called()

    def test_unconfirmed_turn_never_replayed_or_announced_as_completed(self):
        self.mini.goto_target.side_effect = TimeoutError()
        with self.assertLogs("expressive_ai", level="WARNING"):
            message, reply = self.turn()
        self.assertIsNone(message)
        self.assertIn("can't confirm", reply)
        self.assertFalse(self.held.is_set())
        self.mini.goto_target.assert_called_once()
        self.camera.assert_not_called()

    def test_unconfirmed_turn_cannot_continue_a_stale_direction(self):
        self.held.set()
        self.control.last_gaze = "left"
        self.mini.goto_target.side_effect = TimeoutError()
        with self.assertLogs("expressive_ai", level="WARNING"):
            self.turn()
        self.control.offline.clear()
        _, reply = app.execute_look(
            self.control, "Move further.", self.camera, "continue_turn", self.held
        )
        self.assertIn("Which direction", reply)
        self.mini.goto_target.assert_called_once()

    def test_offline_timeout_never_submits(self):
        self.mini.client._is_alive = False
        with self.assertRaises(ControlUnavailable):
            self.control.wait_ready(timeout=0)
        self.mini.goto_target.assert_not_called()

    def test_no_extra_motion_on_a_visual_turn(self):
        response = app.Response(1, 0, Mock(), preserve_view=True)
        moves = Queue()
        moves.put(app.Job(response, ("thoughtful2", Event())))
        app.dispatch_buffer(
            '<motion>{"body_yaw":45}</motion><emotion>yes1</emotion>',
            Queue(),
            moves,
            response,
        )
        moves.put(None)
        self.held.set()
        app.movement_generator(
            moves,
            self.control,
            Mock(list_moves=lambda: ["thoughtful2", "yes1"]),
            self.held,
        )
        self.mini.goto_target.assert_not_called()
        self.mini.set_target.assert_not_called()
        self.assertTrue(self.held.is_set())

    def test_direct_parser_preserves_address_and_visual_intent(self):
        for text in (
            "Spinner, look towards your right.",
            "Turn left.",
            "Minerva, don't look right.",
            "Hey Minerva, look right and describe it.",
        ):
            self.assertIsNone(app.direct_turn(text))
        self.assertEqual(app.direct_turn("Hey, Minerva! Turn to your left."), "left")
        self.assertEqual(app.direct_turn("Look straight ahead", typed=True), "center")
        self.assertEqual(app.direct_turn("Further right.", typed=True), "more_right")
        self.assertEqual(app.direct_turn("Minerva, further up!"), "more_up")
        self.assertIsNone(app.direct_turn("More about India.", typed=True))

    def test_head_only_then_further_and_lookup_with_rotated_base(self):
        from reachy_mini.utils import create_head_pose

        def simulate(*, body_yaw, head, **kwargs):
            self.mini.get_current_joint_positions.return_value = ([body_yaw], [0, 0])
            self.mini.get_current_head_pose.return_value = head

        simulate(body_yaw=math.radians(57), head=create_head_pose(yaw=57))
        self.mini.goto_target.side_effect = simulate
        with patch("ollama.chat") as model:
            for text, body, yaw, pitch in [
                ("Minerva, turn your head towards the right.", 57, 43, 0),
                ("Minerva, turn further right.", 57, 35, 0),
                ("Minerva Lookup.", 57, 35, -9),
                ("Hey Minerva, look further.", 57, 35, -12),
                ("Minerva, turn your head to the center.", 57, 57, -12),
                ("Minerva, turn your body more left.", 67, 67, -12),
            ]:
                with self.subTest(text=text):
                    intent, _, look = app.classify_request(text)
                    self.assertEqual(intent, "chat")
                    message, reply = app.execute_look(
                        self.control, text, self.camera, look, self.held
                    )
                    self.assertIsNotNone(message, reply)
                    target = self.mini.goto_target.call_args.kwargs
                    self.assertAlmostEqual(math.degrees(target["body_yaw"]), body)
                    angles = Rotation.from_matrix(target["head"][:3, :3]).as_euler(
                        "xyz", degrees=True
                    )
                    np.testing.assert_allclose(angles, [0, pitch, yaw], atol=1e-6)
            model.assert_not_called()
            self.camera.assert_not_called()
        self.assertEqual(self.mini.goto_target.call_count, 6)

    def test_no_guess_for_missing_direction_or_negation(self):
        for text in (
            "Never look up.",
            "Minerva, lookup a word.",
            "Minerva, don't turn your head right.",
        ):
            self.assertIsNone(app.direct_turn(text, typed=True))
        for text in ("Minerva turn your body.", "Minerva look further."):
            look = app.direct_turn(text)
            _, reply = app.execute_look(
                self.control, text, self.camera, look, self.held
            )
            self.assertIn("Which direction", reply)
        self.mini.goto_target.assert_not_called()

    def test_hypothetical_or_quoted_direction_cannot_route_a_turn(self):
        with patch("ollama.chat") as chat:
            chat.return_value.message.content = (
                '{"intent":"chat","look":"right","reasoning":false}'
            )
            for text in [
                "Minerva, if I asked you to look to the right, what would happen?",
                "Minerva, don't turn right.",
                'Minerva, say "turn right".',
                "Minerva, never look right when listening.",
            ]:
                self.assertTrue(app.discussing_action(text))
                self.assertEqual(app.classify_request(text), ("chat", False, "none"))
            self.assertFalse(app.discussing_action("Lean in as if you are curious."))

    def test_generated_head_request_cannot_command_body_or_recording(self):
        turn = app.Response(
            1, 0, Mock(), motion_axes=app.requested_axes("Turn your head")
        )
        moves = Queue()
        app.dispatch_buffer(
            '<emotion>yes1</emotion><motion>{"head":{"yaw":-6},"body_yaw":30}</motion>',
            Queue(),
            moves,
            turn,
        )
        moves.put(None)
        body = app.Body(self.control, self.held)
        with patch.object(body, "perform") as perform:
            app.movement_generator(
                moves, self.control, Mock(list_moves=lambda: ["yes1"]), self.held, body
            )
        perform.assert_called_once()
        self.assertEqual(perform.call_args.args[0].value, {"yaw": -6})
        self.mini.goto_target.assert_not_called()

    def test_model_selection_and_body_part_directions(self):
        with patch("ollama.chat") as chat:
            for text, direction, expected in [
                ("Lift only your left antenna slightly.", "left", "none"),
                ("Lean in as if curious.", "center", "none"),
                ("Look left and describe what you see.", "left", "left"),
            ]:
                chat.return_value.message.content = (
                    '{"intent":"chat","reasoning":false,"look":"' + direction + '"}'
                )
                self.assertEqual(
                    app.classify_request("Minerva, " + text, model=app.NEMOTRON)[2],
                    expected,
                )
                self.assertEqual(chat.call_args.kwargs["model"], app.NEMOTRON)
            chat.return_value = iter([])
            app.generate_response(
                chat,
                [],
                {},
                "low",
                app.Response(1, 0, Mock()),
                Queue(),
                Queue(),
                model=app.NEMOTRON,
            )
            self.assertEqual(chat.call_args.kwargs["model"], app.NEMOTRON)
            self.assertIs(chat.call_args.kwargs["think"], True)

    def test_requested_axes_allow_mixed_head_and_antenna_commands(self):
        for text, expected in [
            ("Lift only your left antenna slightly.", {"left": 12}),
            (
                "Tilt your head and raise just your left antenna.",
                {"roll": -5, "left": 12},
            ),
            ("Wiggle your antennas.", {"left": 12, "right": -20}),
            ("Turn your head without moving your body.", {"roll": -5}),
        ]:
            with self.subTest(text=text):
                turn = app.Response(1, 0, Mock(), motion_axes=app.requested_axes(text))
                moves = Queue()
                app.dispatch_buffer(
                    '<emotion>yes1</emotion><adjust>{"head":{"roll":-5},"body_yaw":10,'
                    '"antennas":{"left":12,"right":-20}}</adjust>',
                    Queue(),
                    moves,
                    turn,
                )
                moves.put(None)
                body = app.Body(self.control, self.held)
                with patch.object(body, "perform") as perform:
                    app.movement_generator(
                        moves,
                        self.control,
                        Mock(list_moves=lambda: ["yes1"]),
                        self.held,
                        body,
                    )
                perform.assert_called_once()
                self.assertEqual(perform.call_args.args[0].value, expected)
                self.mini.goto_target.assert_not_called()

    def test_named_turn_waits_for_speech_without_interrupting(self):
        listener = app.Listener(app.classify_request, Mock())
        self.addCleanup(listener.close)
        listener.session = Mock()
        listener.session.transcribe.return_value.text = "Minerva, turn more left."
        listener.echo = Mock(failed=False)
        turn = listener.active = app.Response(1, 0, Mock())
        turn.playing = True
        listener.resume()
        listener.begin()
        listener.finish(np.zeros(16000), 1)
        listener.worker.submit(lambda: None).result(timeout=1)
        self.assertTrue(listener.ready.empty())
        self.assertTrue(listener.listening.is_set())
        self.assertFalse(turn.cancelled.is_set())
        listener.end_response()
        self.assertEqual(listener.ready.get(timeout=1)[3], "more_left")
        self.assertFalse(listener.listening.is_set())

    def test_stop_supersedes_a_deferred_turn_even_if_speech_ends_during_asr(self):
        for finishing in (False, True):
            with self.subTest(finishing=finishing):
                listener = app.Listener(Mock(), Mock())
                self.addCleanup(listener.close)
                listener.session = Mock()
                listener.echo = Mock(failed=False)
                turn = app.Response(1, 0, Mock())
                listener.start_response(turn)
                listener.classify.return_value = ("chat", False, "left")
                listener.session.transcribe.return_value.text = "Minerva, turn left."
                listener.begin()
                listener.finish(np.zeros(16000), 1)
                listener.worker.submit(lambda: None).result(timeout=1)
                self.assertTrue(listener.listening.is_set())
                listener.classify.return_value = ("stop", False, "none")
                listener.session.transcribe.return_value.text = "Stop speaking."
                listener.begin()
                if finishing:
                    listener.end_response()
                    self.assertTrue(listener.ready.empty())
                listener.finish(np.zeros(16000), 2)
                self.assertEqual(listener.ready.get(timeout=1)[1], "stop")
                self.assertEqual(turn.cancelled.is_set(), not finishing)
                listener.pending.clear()
                listener.end_response()
                self.assertTrue(listener.ready.empty())
                self.assertTrue(listener.listening.is_set())

    def test_relative_turn_then_look_up_preserves_yaw(self):
        from reachy_mini.utils import create_head_pose

        self.mini.get_current_joint_positions.return_value = ([math.pi / 4], [0, 0])
        self.mini.get_current_head_pose.return_value = create_head_pose(
            yaw=45, roll=14.3
        )

        def simulate(**kw):
            self.mini.get_current_joint_positions.return_value = (
                [kw["body_yaw"]],
                [0, 0],
            )
            self.mini.get_current_head_pose.return_value = kw["head"]

        self.mini.goto_target.side_effect = simulate
        with patch("ollama.chat") as model:
            for text, expected, angles in [
                ("Minerva, look more towards your left.", "more_left", [0, 0, 57]),
                ("Minerva, look up.", "up", [0, -9, 57]),
                ("Minerva, look higher.", "more_up", [0, -12, 57]),
                ("Minerva, look down.", "down", [0, 9, 57]),
                ("Minerva, move further towards the left.", "more_left", [0, 9, 67]),
            ]:
                self.assertEqual(app.classify_request(text), ("chat", False, expected))
                if expected == "up":
                    self.mini.get_current_head_pose.return_value = create_head_pose(
                        yaw=57, roll=14.3
                    )
                app.execute_look(self.control, text, self.camera, expected, self.held)
                self.assertTrue(self.held.is_set())
                target = self.mini.goto_target.call_args.kwargs
                self.assertAlmostEqual(target["body_yaw"], math.radians(angles[2]))
                self.mini.get_current_head_pose.return_value = target["head"]
                np.testing.assert_allclose(
                    Rotation.from_matrix(target["head"][:3, :3]).as_euler(
                        "xyz", degrees=True
                    ),
                    angles,
                    atol=1e-5,
                )
            _, reply = app.execute_look(
                self.control, text, self.camera, expected, self.held
            )
            self.assertIn("as far", reply)
            self.assertEqual(self.mini.goto_target.call_count, 5)
            self.camera.assert_not_called()
            model.assert_not_called()

    def test_only_idle_recent_followups_can_omit_name(self):
        for phase in ("recent", "expired", "playing"):
            listener = app.Listener(app.classify_request, Mock())
            self.addCleanup(listener.close)
            listener.session = Mock()
            listener.session.transcribe.return_value.text = (
                "Move further towards the left."
            )
            listener.active = app.Response(1, 0, Mock())
            listener.active.delivered.append("I'm looking to my left.")
            listener.end_response()
            listener.playback_tail_until = 0.0
            if phase == "expired":
                listener.followup_until = time.monotonic() - 1
            if phase == "playing":
                listener.active = app.Response(2, 0, Mock())
            listener.begin()
            listener.finish(np.zeros(16000), 1)
            listener.worker.submit(lambda: None).result(timeout=1)
            if phase == "recent":
                self.assertEqual(listener.ready.get_nowait()[3], "more_left")
            else:
                self.assertTrue(listener.ready.empty())

    def test_antennas_do_not_recommand_the_head_at_pitch_limit(self):
        from reachy_mini.utils import create_head_pose

        self.mini.get_current_head_pose.return_value = create_head_pose(pitch=-13.1)
        self.mini.get_current_joint_positions.side_effect = [
            ([0], np.radians(pair)) for pair in ([10, 10], [-5, 25])
        ]
        text = "Minerva, move both of your antennas."
        with patch("expressive_ai.body.time.sleep"):
            message, reply = app.execute_look(
                self.control, text, self.camera, app.direct_request(text), self.held
            )
        self.assertIsNotNone(message, reply)
        self.mini.goto_target.assert_not_called()
        for call in self.mini.set_target.call_args_list:
            self.assertEqual(set(call.kwargs), {"antennas"})
        np.testing.assert_allclose(
            np.degrees(self.mini.set_target.call_args.kwargs["antennas"]), [-5, 25]
        )

    def test_logged_side_turn_and_partial_followup_keep_direction(self):
        from reachy_mini.utils import create_head_pose

        self.mini.get_current_joint_positions.return_value = (
            [math.radians(-38.5)],
            [0, 0],
        )
        self.mini.get_current_head_pose.return_value = create_head_pose(
            yaw=-41.4, pitch=-2.4
        )
        _, reply = self.turn()
        self.assertIn("right", reply)
        self.assertTrue(self.held.is_set())

        def partial(**kwargs):
            self.mini.get_current_joint_positions.return_value = (
                [math.radians(-43.2)],
                [0, 0],
            )
            self.mini.get_current_head_pose.return_value = create_head_pose(
                yaw=-45.4, pitch=-3.3
            )

        self.mini.goto_target.side_effect = partial
        text = "Minerva move even further."
        with patch("expressive_ai.body.time", Mock(monotonic=Mock(side_effect=[0, 2]))):
            _, reply = app.execute_look(
                self.control,
                text,
                self.camera,
                app.classify_request(text)[2],
                self.held,
            )
        self.assertIn("further to my right", reply)
        self.assertAlmostEqual(
            math.degrees(self.mini.goto_target.call_args.kwargs["body_yaw"]), -50.5
        )
        self.assertEqual(self.control.last_gaze, "right")
        self.assertEqual(self.mini.goto_target.call_count, 2)

    def test_logged_translation_requires_forward_progress(self):
        from reachy_mini.utils import create_head_pose

        self.mini.get_current_joint_positions.return_value = ([0], [0, 0])
        text = "Minerva, move forward."
        request = app.classify_request(text)[2]
        for end, expected in [
            (-2.90, "partway"),
            (-4.74, "couldn't confirm"),
            (-6.5, "couldn't confirm"),
        ]:
            with (
                self.subTest(end=end),
                patch(
                    "expressive_ai.body.time", Mock(monotonic=Mock(side_effect=[0, 2]))
                ),
            ):
                self.mini.get_current_head_pose.side_effect = [
                    create_head_pose(x=x, mm=True) for x in (-4.74, end)
                ]
                _, reply = app.execute_look(
                    self.control, text, self.camera, request, self.held
                )
                self.assertIn(expected, reply)
                self.assertEqual(
                    self.control.last_gaze is not None, expected == "partway"
                )

    def test_stalled_motion_cannot_report_success(self):
        from reachy_mini.utils import create_head_pose

        self.mini.get_current_joint_positions.return_value = ([-math.pi / 4], [0, 0])
        self.mini.get_current_head_pose.return_value = create_head_pose(yaw=-45)
        with (
            self.assertLogs(level="WARNING"),
            patch("expressive_ai.body.time", Mock(monotonic=Mock(side_effect=[0, 2]))),
        ):
            msg, reply = app.execute_look(
                self.control,
                "Minerva, look further right",
                self.camera,
                "more_right",
                self.held,
            )
        self.assertIsNone(msg)
        self.assertIn("couldn't confirm", reply)
        self.assertAlmostEqual(
            self.mini.goto_target.call_args.kwargs["body_yaw"], math.radians(-57)
        )

    def test_followups_use_current_view_or_recorded_emotion(self):
        for text, look, expression in [
            ("What do you see?", "current", None),
            ("Show me a scared emotion.", "none", "scared1"),
            ("Try simulating anger.", "none", "furious1"),
        ]:
            self.assertEqual(app.classify_request(text)[0], "ignore")
            self.assertEqual(
                app.classify_request("Minerva, " + text), ("chat", False, look)
            )
            listener = app.Listener(app.classify_request, Mock())
            self.addCleanup(listener.close)
            listener.session = Mock()
            listener.session.transcribe.return_value.text = text
            listener.resume()
            listener.followup_until = time.monotonic() + 10
            listener.finish(np.zeros(8000), 1)
            self.assertEqual(listener.ready.get(timeout=1)[1:4], ("chat", False, look))
            self.assertEqual(app.requested_expression(text), expression)
        self.assertIsNone(app.requested_expression("Do you feel angry?"))
        self.assertIsNone(app.requested_expression("Don't show me a scared emotion."))

    def test_unreachable_recording_scales_the_entire_head_track(self):
        from reachy_mini.utils import create_head_pose

        move = Mock()
        move.evaluate.side_effect = lambda t: (
            create_head_pose(z=40 if t else 10, mm=True),
            [0.2, -0.2],
            0.0,
        )
        frames = app.checked_recording(move, 0.02, "test")
        self.assertEqual(len(frames), 2)
        first, last = [head[2, 3] for head, _, _ in frames]
        self.assertGreater(first, 0)
        self.assertLess(last, 0.04)
        self.assertAlmostEqual(last, 4 * first)
        for _, antennas, yaw in frames:
            self.assertEqual(antennas, [0.2, -0.2])
            self.assertEqual(yaw, 0.0)

    def test_recording_continues_at_paused_frame_after_outage(self):
        from reachy_mini.motion.recorded_move import RecordedMove

        frames = [
            {"head": np.eye(4).tolist(), "antennas": [0, 0], "body_yaw": yaw}
            for yaw in (0.0, 0.1)
        ]
        move = RecordedMove(
            {"description": "test", "time": [0.0, 0.1], "set_target_data": frames}
        )
        turn = app.Response(1, 0, Mock())

        def drop_once(**kwargs):
            if self.mini.set_target.call_count == 2:
                raise ConnectionError("lost")

        self.mini.set_target.side_effect = drop_once

        def reconnect(_):
            self.control.offline.clear()
            return False

        self.control.offline.set()
        with (
            patch.object(self.control.stop, "wait", side_effect=reconnect),
            self.assertLogs(level="WARNING"),
        ):
            app.play_recording(self.control, move, turn, self.held, "test")
        self.assertTrue(turn.motion_started)
        self.assertEqual(self.mini.goto_target.call_count, 2)
        self.assertGreater(self.mini.goto_target.call_args.kwargs["body_yaw"], 0.0)
        self.assertAlmostEqual(self.mini.set_target.call_args.kwargs["body_yaw"], 0.1)

    def test_cancel_during_outage_does_not_start_gesture(self):
        cancel = Event()
        self.control.offline.set()
        with patch.object(
            self.control.stop, "wait", side_effect=lambda _: cancel.set()
        ):
            self.assertFalse(self.control.wait_ready(cancel=cancel))
