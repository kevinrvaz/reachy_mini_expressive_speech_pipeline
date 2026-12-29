"""Regression checks for the combined emotion and antenna switch."""

from contextlib import nullcontext
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import expressive_ai as app
from expressive_ai.body import read_pose


def chunk(content="", thinking=""):
    return SimpleNamespace(message=SimpleNamespace(content=content, thinking=thinking))


class NoEmotionsTest(TestCase):
    def test_antenna_only_targets_stop_at_the_sdk_boundary(self):
        mini = Mock()
        control = app.MotionControl(mini, antennas_enabled=False)
        control.set_target(antennas=[0, 0])
        control.goto_target(antennas=[0, 0], duration=0.5)
        mini.set_target.assert_not_called()
        mini.goto_target.assert_not_called()
        pose = np.eye(4)
        control.goto_target(pose, [-0.5, 0.5], 0.7, body_yaw=0.0)
        mini.goto_target.assert_called_once_with(head=pose, duration=0.7, body_yaw=0.0)

    def test_explicit_wake_recovers_when_restarting_in_a_different_mode(self):
        from reachy_mini.reachy_mini import (
            INIT_ANTENNAS_JOINT_POSITIONS,
            INIT_HEAD_POSE,
            SLEEP_ANTENNAS_JOINT_POSITIONS,
            SLEEP_HEAD_POSE,
        )

        mini = Mock()
        mini.client._is_alive = True
        standard = app.MotionControl(mini)
        parked = app.MotionControl(mini, antennas_enabled=False)
        for lowered in (True, False):
            for folded in (True, False):
                mini.get_current_head_pose.return_value = (
                    SLEEP_HEAD_POSE if lowered else INIT_HEAD_POSE
                )
                mini.get_current_joint_positions.return_value = (
                    [0],
                    SLEEP_ANTENNAS_JOINT_POSITIONS
                    if folded
                    else INIT_ANTENNAS_JOINT_POSITIONS,
                )
                self.assertEqual(standard.sleeping(), lowered and folded)
                self.assertEqual(
                    standard.sleeping(include_partial=True), lowered or folded
                )
                self.assertEqual(parked.sleeping(), lowered)
                self.assertEqual(parked.sleeping(include_partial=True), lowered)
        mini.goto_target.assert_not_called()
        mini.wake_up.assert_not_called()

    def test_flag_skips_recordings_and_primes_the_same_prompt_used_for_replies(self):
        mini = Mock()
        mini.get_current_joint_positions.return_value = ([0], [0, 0])
        mini.get_current_head_pose.return_value = np.eye(4)
        recordings = Mock()
        chat = Mock(side_effect=[None, iter([chunk("<sentence>Hello!</sentence>")])])
        spoken = []

        def collect(queue, *_):
            while True:
                job = queue.get()
                queue.task_done()
                if job is None:
                    return
                if job.value:
                    spoken.append(job.value)

        modules = {
            "kokoro": SimpleNamespace(KPipeline=lambda **_: Mock(return_value=[])),
            "ollama": SimpleNamespace(
                Client=lambda **_: nullcontext(SimpleNamespace(chat=chat))
            ),
            "reachy_mini.motion.recorded_move": SimpleNamespace(
                RecordedMoves=recordings
            ),
        }
        with (
            patch.dict("sys.modules", modules),
            patch("reachy_mini.ReachyMini", return_value=nullcontext(mini)),
            patch.object(app, "live_dashboard", return_value=nullcontext(None)),
            patch.object(app, "speech_generator", collect),
            patch.object(app, "requested_expression") as select,
            patch(
                "builtins.input",
                side_effect=[
                    "Show me a scared emotion.",
                    "Move both of your antennas.",
                    "Hi Minerva.",
                    EOFError,
                ],
            ),
        ):
            app.main(["--text", "--no-emotions", "--no-autonomy"])
        recordings.assert_not_called()
        select.assert_not_called()
        mini.goto_target.assert_not_called()
        mini.set_target.assert_not_called()
        self.assertEqual(
            spoken,
            [
                "Emotion animations are disabled.",
                "Antenna movement is disabled.",
                "Hello!",
            ],
        )
        warmup, reply = chat.call_args_list
        system = reply.kwargs["messages"][0]["content"]
        self.assertIn(app.LOCAL_TIME_LABEL, system)
        self.assertEqual(
            warmup.kwargs["messages"][0]["content"].partition(app.LOCAL_TIME_LABEL)[0],
            system.partition(app.LOCAL_TIME_LABEL)[0],
        )
        self.assertIn("<gesture>", system)
        for instruction in ("cheerful1", "<mood>", '"antennas":', "$expressions"):
            self.assertNotIn(instruction, system)
        self.assertIn("cheerful1", app.initial_messages()[0]["content"])

    def test_unexpected_model_tags_do_not_consume_the_motion_budget_or_speech(self):
        response = app.Response(1, 0, Mock(), emotions_enabled=False)
        speech, moves = Queue(), Queue()
        chat = Mock(
            return_value=iter(
                [
                    chunk(thinking="thinking"),
                    chunk("<emo"),
                    chunk(
                        "tion>scared1</emotion><mood>curious</mood><sentence>One.</sentence>"
                    ),
                    chunk('<motion>{"antennas":{"left":16}}</motion>'),
                    chunk(
                        '<adjust>{"head":{"roll":4},"antennas":{"right":8}}</adjust>'
                    ),
                    chunk("<gesture>nod</gesture><sentence>Two.</sentence>"),
                ]
            )
        )
        app.generate_response(chat, [], {}, True, response, speech, moves)
        self.assertEqual([job.value for job in speech.queue], ["One.", "Two."])
        self.assertEqual(response.motion_count, 2)
        self.assertEqual(
            [job.value for job in moves.queue],
            [app.Action("adjust", {"roll": 4}), app.Action("gesture", "nod")],
        )

    def test_parked_antenna_angles_cannot_block_head_motion(self):
        mini = Mock()
        mini.get_current_joint_positions.return_value = ([0], [-3.05, 3.05])
        mini.get_current_head_pose.return_value = np.eye(4)
        control = app.MotionControl(mini, antennas_enabled=False)
        self.assertIsNotNone(read_pose(control))
        body = app.Body(control, Event())
        fast = SimpleNamespace(is_set=lambda: False, wait=lambda _: False)
        body.perform(app.Action("motion", {"left": 20}), fast)
        mini.set_target.assert_not_called()
        body.perform(app.Action("adjust", {"pitch": -4, "right": 10}), fast)
        self.assertEqual(set(control.last_gaze.changes), {"pitch"})
        mini.set_target.assert_called()
        for call in mini.set_target.call_args_list:
            self.assertNotIn("antennas", call.kwargs)
        mini.get_current_head_pose.return_value[2, 3] = -0.044
        self.assertIsNone(read_pose(control, report=False))
