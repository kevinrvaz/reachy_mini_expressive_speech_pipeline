import math
import unittest
from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import reachy_mini
from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics
from scipy.spatial.transform import Rotation

from expressive_ai import dispatch_buffer, movement_generator
from expressive_ai.body import (
    AXES,
    LIMIT,
    MOODS,
    NEUTRAL,
    SPEED,
    Action,
    Attention,
    Body,
    sdk_target,
    trajectory,
)
from expressive_ai.playback import Job, Response


class Control:
    generation = 0

    def __init__(self):
        self.commands = []
        self.present = NEUTRAL.copy()

    def available(self):
        return True

    def get_pose(self):
        t = sdk_target(self.present)
        return t["head"], [t["body_yaw"]], t["antennas"]

    def set_target(self, **kwargs):
        self.commands.append(kwargs)


FAST = SimpleNamespace(is_set=lambda: False, wait=lambda seconds: False)


class BodyTest(unittest.TestCase):
    def setUp(self):
        self.control = Control()
        self.body = Body(self.control, Event())
        self.response = Response(1, 0, Mock())

    def test_partial_tags_and_bad_data_cannot_block_speech(self):
        speech, moves = Queue(), Queue()
        with self.assertLogs("expressive_ai", level="WARNING"):
            tail = dispatch_buffer(
                '<motion>{"head":{"yaw":NaN}}</motion><motion>{"lean":true}</motion><motion>{"antennas":{"left":',
                speech,
                moves,
                self.response,
            )
        tail = dispatch_buffer(
            tail
            + "30}}</motion><sentence>Here.</sentence><gesture>nod</gesture><mood>curious</mood><emotion>yes1</emotion><gesture>shake</gesture>",
            speech,
            moves,
            self.response,
        )
        self.assertEqual(tail, "")
        self.assertEqual(speech.get().value, "Here.")
        self.assertEqual(moves.qsize(), 4)
        self.assertEqual(moves.get().value.value, {"left": 30})
        self.assertEqual(moves.get().value.value, "nod")
        self.assertEqual(moves.get().value.value, "curious")
        self.assertEqual(moves.get().value, "yes1")

    def test_numbered_mood_never_starts_a_recording(self):
        self.assertEqual(
            Action.parse("mood", "attentive1"), Action("mood", "attentive")
        )
        with self.assertRaises(ValueError):
            Action.parse("mood", "unknown1")

    def test_invalid_commands(self):
        for text in (
            "[]",
            "{}",
            '{"duration":1}',
            '{"lean":null}',
            '{"head":{"x":"8"}}',
            '{"head":{"yaw":1e99}}',
            '{"head":{"yaw":180}}',
            '{"body_yaw":1,"duration":-1}',
            '{"motor":1}',
            '{"antennas":{"yaw":2}}',
        ):
            with self.assertRaises(ValueError):
                Action.parse("motion", text)

    def test_slew_limits_and_axes(self):
        path = np.array([-LIMIT, *trajectory(-LIMIT, LIMIT * 10, 0.2)])
        np.testing.assert_allclose(path[-1], LIMIT)
        self.assertTrue((np.abs(np.diff(path, axis=0)) * 50 <= SPEED + 1e-6).all())
        a = Action.parse(
            "motion",
            '{"body_yaw":21,"head":{"yaw":5,"roll":8},"lean":0.5,"antennas":{"left":32,"right":-8}}',
        )
        self.body.perform(a, FAST)
        t = self.control.commands[-1]
        np.testing.assert_allclose(np.degrees(t["antennas"]), [-8, 32])
        np.testing.assert_allclose(t["head"][:3, 3], [0.004, 0, 0])
        self.assertAlmostEqual(math.degrees(t["body_yaw"]), 21)
        self.assertAlmostEqual(
            Rotation.from_matrix(t["head"][:3, :3]).as_euler("xyz", degrees=True)[2], 26
        )

    def test_gesture_returns_to_held_orientation(self):
        self.control.present[0] = 45
        self.body.held.set()
        self.body.engage(self.response)
        self.body.attention.face = (1, -1, 0)
        self.body.tick(1)
        self.assertFalse(self.control.commands)
        self.body.perform(Action.parse("gesture", "nod"), FAST)
        self.assertTrue(self.body.held.is_set())
        self.assertTrue(
            all(math.isclose(t["body_yaw"], math.pi / 4) for t in self.control.commands)
        )
        np.testing.assert_allclose(self.body.pose, self.control.present, atol=1e-9)

    def test_generated_neck_pose_preserves_extended_base(self):
        self.control.present[0] = 57
        self.body.perform(Action.parse("motion", '{"head":{"yaw":-14}}'), FAST)
        self.assertTrue(self.control.commands)
        for target in self.control.commands:
            self.assertAlmostEqual(math.degrees(target["body_yaw"]), 57)
        np.testing.assert_allclose(self.body.pose[:2], [57, -14], atol=1e-6)
        self.assertTrue(self.body.held.is_set())

    def test_cancel_and_reconnect_reacquire_measured_pose(self):
        cancel = Event()

        def move(**kwargs):
            self.control.commands.append(kwargs)
            cancel.set()

        self.control.set_target = move
        self.body.perform(Action.parse("gesture", "tilt"), cancel)
        self.assertEqual(len(self.control.commands), 1)
        self.control.generation += 1
        self.control.present[0] = 25
        self.body.sync()
        self.assertAlmostEqual(self.body.pose[0], 25)
        self.control.present[6] = -44
        self.control.generation += 1
        self.assertFalse(self.body.sync())

    def test_queued_action_honors_cancellation_and_preserves_mood(self):
        q = Queue()
        self.response.cancel()
        q.put(Job(self.response, Action.parse("gesture", "shake")))
        q.put(Action.parse("mood", "playful"))
        q.put(None)
        movement_generator(
            q, self.control, Mock(list_moves=list), self.body.held, self.body
        )
        self.assertFalse(self.control.commands)
        self.assertGreater(self.body.mood[3], MOODS["calm"][3])
        self.body.engage(Response(2, 0, Mock()))
        self.assertGreater(self.body.mood[3], MOODS["calm"][3])

    def test_idle_listen_speak_and_sleep(self):
        self.body.tick(1)
        self.assertFalse(self.control.commands)
        self.body.engage(self.response)
        self.body.listening.set()
        self.body.tick(2)
        self.assertGreater(self.body.pose[4], 0)
        self.body.listening.clear()
        self.response.playing = True
        self.response.speech_level = 0.9
        self.body.tick(2.04)
        self.assertGreater(self.body.pose[2], 0)
        with self.body.exclusive():
            self.body.enabled = False
        self.body.tick(3)
        self.assertEqual(len(self.control.commands), 2)

    def test_first_utterance_wiggles_then_restores_only_antennas(self):
        self.control.present[7:] = [-21, 8]
        self.body.listening.set()
        for frame in range(48):
            self.body.tick(1 + frame * 0.04)
        self.body.listening.clear()
        for frame in range(48, 52):
            self.body.tick(1 + frame * 0.04)
        commands = self.control.commands
        self.assertTrue(all(set(c) == {"antennas"} for c in commands))
        angles = np.degrees([c["antennas"] for c in commands])
        delta = angles - self.control.present[7:]
        np.testing.assert_allclose(delta[:, 0], -delta[:, 1], atol=1e-8)
        swings = delta[np.abs(delta[:, 0]) > 1, 0]
        self.assertGreater(np.count_nonzero(np.diff(np.sign(swings))), 7)
        self.assertTrue((np.ptp(angles, axis=0) > 9).all())
        self.assertTrue(
            (np.abs(np.diff(angles, axis=0)) <= SPEED[7:] * 0.04 + 1e-6).all()
        )
        np.testing.assert_allclose(delta[-1], 0, atol=1e-8)
        count = len(commands)
        self.body.tick(4)
        self.assertEqual(len(commands), count)

    def test_listening_keeps_normal_attention_and_limits_both_antennas(self):
        self.control.present[7:] = [-44, 44]
        self.body.engage(self.response)
        self.body.listening.set()
        for frame in range(25):
            self.body.tick(1 + frame * 0.04)
        angles = np.degrees([c["antennas"] for c in self.control.commands])
        self.assertTrue((np.abs(angles) <= LIMIT[7:]).all())
        self.assertTrue((np.ptp(angles, axis=0) > 5).all())
        self.assertGreater(self.body.pose[4], 1)

    def test_indicator_respects_sleep_stop_speaker_and_no_autonomy(self):
        self.body.held.set()
        self.body.listening.set()
        self.body.autonomy = False
        self.body.tick(1.1)
        self.body.autonomy = True
        self.body.enabled = False
        self.body.tick(1.3)
        self.body.engage(self.response)
        self.response.playing = True
        self.body.tick(1.5)
        self.response.playing = False
        # Folded pose measured on the sleeping robot.
        self.control.present[:] = [2.9, -1.1, 25.6, 0.1, -21.2, 0.6, -44, -174.8, 174.7]
        with self.assertLogs(level="WARNING"):
            self.body.tick(1.7)
        self.assertFalse(self.control.commands)

    def test_antenna_motion_does_not_override_a_new_pose(self):
        self.body.held.set()
        self.body.listening.set()
        self.body.tick(1.1)
        self.assertTrue(self.control.commands)
        self.body.listening.clear()
        self.control.generation += 1
        self.control.present[7:] = [-30, 12]
        self.body.tick(1.14)
        self.assertEqual(len(self.control.commands), 1)
        self.body.listening.set()
        self.body.tick(1.18)
        self.body.listening.clear()
        self.body.perform(Action("motion", {"left": 25}), FAST)
        count = len(self.control.commands)
        self.body.tick(1.22)
        self.assertEqual(len(self.control.commands), count)
        np.testing.assert_allclose(self.body.pose[7:], [-30, 25])

    def test_model_antenna_command_ignores_unrelated_pitch_limit(self):
        self.control.present[2] = -25.9
        self.body.perform(Action("adjust", {"left": 15}), FAST)
        self.assertTrue(self.control.commands)
        self.assertTrue(all(set(c) == {"antennas"} for c in self.control.commands))
        np.testing.assert_allclose(self.body.pose[[2, 7, 8]], [-25.9, -10, 25])
        self.control.commands.clear()
        with self.assertLogs(level="WARNING"):
            self.body.perform(Action("gesture", "nod"), FAST)
        self.assertFalse(self.control.commands)

    def test_face_location_largest_face_deadband_and_stale(self):
        detector = Mock()
        detector.detect.return_value = (
            1,
            np.array([[210, 50, 30, 30], [20, 40, 75, 75]]),
        )
        self.body.engage(self.response)
        self.body.attention.observe(np.zeros((192, 320, 3), np.uint8), detector, 10)
        self.body.tick(10)
        self.assertGreater(self.body.pose[0], 0)
        self.assertLess(self.body.pose[2], 0)
        target = self.body.rest.copy()
        self.body.attention.face = (10.2, 0, 0)
        self.body.tick(10.2)
        self.body.attention.face = (11, -1, 1)
        self.body.tick(12)
        np.testing.assert_array_equal(target, self.body.rest)

    def test_scene_change(self):
        attention = Attention()
        detector = None
        frame = np.zeros((192, 320, 3), np.uint8)
        attention.observe(frame, detector, 1)
        frame[20:90, :70] = 255
        attention.observe(frame, detector, 2)
        self.assertGreater(attention.change[1], 0)

    def test_headless_reachy_mujoco(self):
        root = Path(reachy_mini.__file__).parent
        model = mujoco.MjModel.from_xml_path(
            str(root / "descriptions/reachy_mini/mjcf/scene.xml")
        )
        data = mujoco.MjData(model)
        ik = AnalyticalKinematics()
        limits = model.actuator_ctrlrange[:7]

        def step(head, body_yaw, antennas):
            joints = ik.ik(head, body_yaw)
            self.assertTrue(((limits[:, 0] <= joints) & (joints <= limits[:, 1])).all())
            data.ctrl[:7] = joints
            # Match the SDK MuJoCo backend's antenna convention.
            data.ctrl[7:] = -np.asarray(antennas)
            mujoco.mj_step(model, data, nstep=round(0.02 / model.opt.timestep))

        self.control.set_target = step
        self.control.present[5:7] = [11.6, 18.9]
        for _ in range(70):
            step(**sdk_target(self.control.present))
        self.body.engage(self.response)
        last = self.control.present.copy()
        for frame in range(45):
            self.body.tick(1 + frame * 0.04)
            self.assertTrue(
                (np.abs(self.body.pose - last) <= SPEED * 0.05 + 1e-6).all()
            )
            self.assertAlmostEqual(self.body.pose[0], 0)
            last = self.body.pose.copy()
        self.assertTrue((np.abs(last) <= LIMIT + 1e-6).all())
        for sign in (1, -1, 0):
            pose = LIMIT * sign
            self.body.perform(
                Action("motion", dict(zip(AXES, pose, strict=True))), FAST
            )
            self.body.perform(Action.parse("gesture", "nod" if sign else "shake"), FAST)
            angles = Rotation.from_matrix(
                data.site("head").xmat.reshape(3, 3)
            ).as_euler("xyz", degrees=True)
            self.assertAlmostEqual(angles[2], 67 * sign, delta=5)
        self.assertTrue(np.isfinite(data.qpos).all())
        self.assertFalse(data.warning.number.any())
