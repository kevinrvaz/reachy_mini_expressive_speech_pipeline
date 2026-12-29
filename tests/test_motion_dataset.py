"""Replay the command corpus with Reachy's own MJCF, IK and measured pose feedback."""

import json
import os
import unittest
from itertools import product
from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
import reachy_mini
from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics
from reachy_mini.motion.goto import GotoMove, InterpolationTechnique

import expressive_ai as app
from expressive_ai.body import AXES, LIMIT, NEUTRAL, read_pose, sdk_target


class Sim:
    generation = 0
    last_gaze = None

    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.ik = AnalyticalKinematics()
        self.data.ctrl[:] = self.targets(**sdk_target(NEUTRAL))
        mj.mj_step(model, self.data, nstep=500)
        self.commands = 0
        self.views = []

    def available(self):
        return True

    def wait_ready(self, *, cancel=None):
        return cancel is None or not cancel.is_set()

    def get_pose(self):
        head = self.data.site("head")
        pose = np.eye(4)
        pose[:3, :3] = head.xmat.reshape(3, 3)
        pose[:3, 3] = head.xpos - [0, 0, 0.177]
        joints = [
            self.data.joint(self.model.actuator(i).name).qpos[0] for i in range(9)
        ]
        return pose, joints[:7], -np.array(joints[7:])

    def targets(self, head, body_yaw, antennas=None):
        joints = self.ik.ik(head, body_yaw)
        limits = self.model.actuator_ctrlrange[:7]
        if not np.all((joints >= limits[:, 0]) & (joints <= limits[:, 1])):
            raise AssertionError(f"Unreachable target {joints}")
        return np.r_[
            joints,
            -np.asarray(antennas) if antennas is not None else self.data.ctrl[-2:],
        ]

    def goto_target(self, head, body_yaw, duration, antennas=None):
        pose, joints, ears = self.get_pose()
        move = GotoMove(
            pose,
            head,
            ears,
            None if antennas is None else np.asarray(antennas),
            joints[0],
            body_yaw,
            duration,
            InterpolationTechnique.MIN_JERK,
        )
        for t in np.linspace(0, duration, round(duration * 50) + 1):
            frame, positions, yaw = move.evaluate(t)
            self.set_target(head=frame, body_yaw=yaw, antennas=positions)
        self.settle()

    def settle(self):
        mj.mj_step(self.model, self.data, nstep=150)

    def set_target(self, **kwargs):
        if set(kwargs) == {"antennas"}:
            self.data.ctrl[-2:] = -np.asarray(kwargs["antennas"])
        else:
            self.data.ctrl[:] = self.targets(**kwargs)
        mj.mj_step(self.model, self.data, nstep=10)
        self.commands += 1

    def frame(self, *, after):
        forward = self.data.site("head").xmat.reshape(3, 3)[:, 0]
        self.views.append(np.degrees(np.arctan2(forward[1], forward[0])))
        # Distinct BGR frames based on the actual simulated viewing direction.
        yaw = self.views[-1]
        color = (0, 0, 255) if yaw > 20 else (255, 0, 0) if yaw < -20 else (0, 255, 0)
        return np.full((128, 128, 3), color, np.uint8)


class MovementDataset(TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(reachy_mini.__file__).parent
        cls.model = mj.MjModel.from_xml_path(
            str(root / "descriptions/reachy_mini/mjcf/scene.xml")
        )

    def test_no_emotions_keeps_antennas_parked_across_motion_and_power(self):
        sim = Sim(self.model)
        mini = Mock()
        mini.client._is_alive = True
        mini.get_current_head_pose.side_effect = lambda: sim.get_pose()[0]
        mini.get_current_joint_positions.side_effect = lambda: sim.get_pose()[1:]
        mini.goto_target.side_effect = sim.goto_target
        mini.set_target.side_effect = sim.set_target
        control = app.MotionControl(mini, antennas_enabled=False)
        held = Event()
        body = app.Body(control, held)
        start = sim.get_pose()[2]
        body.listening.set()
        body.tick(1.1)
        self.assertEqual(sim.commands, 0)
        response = app.Response(1, 0, Mock(), emotions_enabled=False)
        body.engage(response)
        for i in range(60):
            if i == 20:
                body.listening.clear()
            if i == 40:
                response.playing = True
                response.speech_level = 0.9
            body.tick(2 + 0.04 * i)
        mini.set_target.assert_called()
        sim.settle()
        response.playing = False

        def request(prompt):
            look = app.direct_request(prompt, allow_bare=True)
            return app.execute_look(control, prompt, sim.frame, look, held)[1]

        before = read_pose(sim)[3]
        reply = request("Tilt your head right and raise your left antenna.")
        self.assertIn("disabled", reply)
        self.assertGreater(read_pose(sim)[3], before + 3)
        self.assertEqual(set(control.last_gaze.changes), {"roll"})
        before = read_pose(sim)[3]
        request("Move more.")
        self.assertGreater(read_pose(sim)[3], before + 3)
        count = sim.commands
        self.assertIn("disabled", request("Move both of your antennas."))
        body.listening.set()
        body.tick(6.1)
        self.assertEqual(sim.commands, count)

        control.goto_sleep()
        self.assertTrue(control.sleeping())
        control.wake_up()
        self.assertFalse(control.sleeping())
        mini.goto_sleep.assert_not_called()
        mini.wake_up.assert_not_called()
        for call in mini.goto_target.call_args_list + mini.set_target.call_args_list:
            self.assertNotIn("antennas", call.kwargs)
        np.testing.assert_allclose(sim.get_pose()[2], start, atol=np.radians(0.15))

    def test_combined_limits(self):
        sim = Sim(self.model)
        for signs in product((-1, 1), repeat=7):
            pose = LIMIT * np.array([*signs, 0, 0])
            sim.targets(**sdk_target(pose))

    def test_confirmed_stop_during_scan_skips_remaining_views(self):
        sim = Sim(self.model)
        response = app.Response(1, 0, lambda *_: None)
        listener = app.Listener(lambda text: ("stop", False, "none"), lambda *_: None)
        self.addCleanup(listener.close)
        listener.session = SimpleNamespace(
            transcribe=lambda *args, **kwargs: SimpleNamespace(text="Stop moving.")
        )
        listener.echo = SimpleNamespace(failed=False)
        listener.start_response(response)
        attempts = []

        def lost_frame(*, after):
            attempts.append(after)
            listener.begin()
            listener.finish(np.ones(8000, np.float32), 1)
            listener.ready.get(timeout=2)

        app.execute_look(
            sim,
            "Minerva, scan the room.",
            lost_frame,
            "around",
            Event(),
            cancel=response.cancelled,
        )
        self.assertTrue(response.cancelled.is_set())
        self.assertEqual(len(attempts), 1)
        self.assertGreater(read_pose(sim)[0], 35)

    def test_head_only_inspection_gets_a_frame_without_moving_base(self):
        sim = Sim(self.model)
        prompt = "Minerva, turn your head right and tell me what you see."
        _, _, look = app.classify_request(prompt)
        self.assertEqual(look, "head_right")
        message, acknowledgement = app.execute_look(
            sim, prompt, sim.frame, look, Event()
        )
        self.assertIsNone(acknowledgement)
        self.assertEqual(len(message["images"]), 1)
        self.assertIn("right", message["content"])
        np.testing.assert_allclose(sim.views, [-14], atol=3)
        self.assertLess(abs(read_pose(sim)[0]), 1)

    def test_autonomous_attention_then_hold_and_disable(self):
        sim = Sim(self.model)
        body = app.Body(sim, Event())
        body.engage(app.Response(1, 0, lambda *_: None))
        for tick in range(60):
            now = 1 + tick * 0.04
            if tick % 8 == 0:
                body.attention.face = (now, 0.65, -0.5)
            body.tick(now)
        sim.settle()
        pose = read_pose(sim)
        self.assertGreater(pose[0], 5)
        self.assertGreater(pose[1], 3)
        self.assertLess(pose[2], -2)
        body.held.set()
        commands = sim.commands
        body.attention.face = (4, -1, 1)
        body.tick(4)
        self.assertEqual(sim.commands, commands)
        body.held.clear()
        body.enabled = False
        body.tick(5)
        self.assertEqual(sim.commands, commands)

    def test_voice_followup_after_translation(self):
        sim = Sim(self.model)
        held = Event()
        listener = app.Listener(app.classify_request, lambda *_: None)
        self.addCleanup(listener.close)
        listener.session = SimpleNamespace()
        listener.resume()
        with patch("ollama.chat") as chat:
            for text in ("Minerva, lean forward.", "Move more."):
                listener.session.transcribe = lambda *args, text=text, **kwargs: (
                    SimpleNamespace(text=text)
                )
                listener.begin()
                listener.finish(np.zeros(16000), 1)
                prompt, intent, _, request, _ = listener.ready.get(timeout=2)
                listener.pending.clear()
                self.assertEqual(intent, "chat")
                before = read_pose(sim)[4]
                _, reply = app.execute_look(sim, prompt, sim.frame, request, held)
                self.assertGreater(read_pose(sim)[4], before + 1, reply)
                listener.active = app.Response(1, 0, lambda *_: None)
                listener.active.delivered.append(reply)
                listener.end_response()
                listener.playback_tail_until = 0
            chat.assert_not_called()

    def test_listening_while_holding_a_side_view(self):
        sim = Sim(self.model)
        start = NEUTRAL.copy()
        start[0] = 38
        start[7:] = [-17, 23]
        sim.goto_target(**sdk_target(start), duration=1.2)
        initial = read_pose(sim)
        head_controls = sim.data.ctrl[:7].copy()
        held = Event()
        held.set()
        body = app.Body(sim, held)
        body.engage(None)
        body.listening.set()
        samples = []
        for i in range(53):
            if i == 48:
                body.listening.clear()
            before = sim.data.time
            body.tick(1 + i * 0.04)
            # Complete the 40 ms tick even if set_target already advanced time.
            remaining = 0.04 - (sim.data.time - before)
            mj.mj_step(
                sim.model, sim.data, nstep=round(remaining / sim.model.opt.timestep)
            )
            np.testing.assert_array_equal(sim.data.ctrl[:7], head_controls)
            samples.append(read_pose(sim)[7:])
        self.assertTrue((np.ptp(samples, axis=0) > 7).all())
        sim.settle()
        np.testing.assert_allclose(read_pose(sim), initial, atol=0.5)
        self.assertTrue(held.is_set())
        self.assertFalse(sim.data.warning.number.any())

    def test_stalled_scan_does_not_label_a_view(self):
        sim = Sim(self.model)
        with (
            patch.object(sim, "goto_target"),
            patch("expressive_ai.body.time") as clock,
            self.assertLogs(level="WARNING"),
        ):
            clock.monotonic.side_effect = [0, 1]
            msg, reply = app.execute_look(
                sim, "Scan surroundings", sim.frame, "around", Event()
            )
        self.assertIsNone(msg)
        self.assertIn("couldn't confirm", reply)
        self.assertFalse(sim.views)

    @unittest.skipUnless(
        os.getenv("MINERVA_TEST_RECORDINGS") == "1", "requires cached emotion library"
    )
    def test_recordings(self):
        from math import nextafter

        from reachy_mini.motion.recorded_move import RecordedMoves

        model = self.model
        recordings = RecordedMoves("pollen-robotics/reachy-mini-emotions-library")
        names = recordings.list_moves()
        self.assertTrue(names)
        for name in names:
            with self.subTest(name=name):
                sim = Sim(model)
                move = recordings.get(name)
                frames = app.checked_recording(
                    move, nextafter(app.movement_end(move), 0.0), name
                )
                head, ears, yaw = frames[0]
                sim.goto_target(head, yaw, 1.0, ears)
                for head, ears, yaw in frames:
                    sim.set_target(head=head, body_yaw=yaw, antennas=ears)
                sim.settle()
                self.assertIsNotNone(read_pose(sim), name)
                self.assertTrue(np.isfinite(sim.data.qpos).all())
                self.assertFalse(sim.data.warning.number.any())
        print(f"Simulated {len(names)} recordings")

    @unittest.skipUnless(
        os.getenv("MINERVA_TEST_RECORDINGS") == "1", "requires cached emotion library"
    )
    def test_thinking_can_stop_on_any_frame(self):
        from math import nextafter

        from reachy_mini.motion.recorded_move import RecordedMoves

        move = RecordedMoves("pollen-robotics/reachy-mini-emotions-library").get(
            "thoughtful2"
        )
        frames = app.checked_recording(
            move, nextafter(app.movement_end(move), 0.0), "thinking", loop=True
        )
        sim = Sim(self.model)
        head, ears, yaw = frames[0]
        sim.goto_target(head, yaw, 1.0, ears)
        pitches = []
        for head, ears, yaw in frames:
            sim.set_target(head=head, body_yaw=yaw, antennas=ears)
            pose = read_pose(sim)
            self.assertIsNotNone(pose)
            pitches.append(pose[2])
        self.assertGreater(np.ptp(pitches), 4)
        self.assertFalse(sim.data.warning.number.any())

    @unittest.skipUnless(
        os.getenv("MINERVA_TEST_OLLAMA") == "1", "requires local Ollama"
    )
    def test_live_model_in_sim(self):
        from ollama import Client

        client = Client(host="http://127.0.0.1:11434", timeout=90)

        self.addCleanup(client.close)
        model = os.getenv("MINERVA_TEST_MODEL", app.DEFAULT_LLM)

        def chat(**kwargs):
            kwargs.setdefault("options", {"temperature": 0})
            return client.chat(**kwargs)

        for prompt, axis in [
            ("Minerva, give me a gentle nod.", "pitch"),
            ("Minerva, lift only your left antenna slightly.", "left"),
            ("Minerva, lean in a little as if you are curious.", "x"),
            ("Minerva, take a look around and tell me what you notice.", "scan"),
        ]:
            with self.subTest(prompt=prompt):
                sim = Sim(self.model)
                held = Event()
                body = app.Body(sim, held)
                intent, mode, look = app.classify_request(
                    prompt, model=model, chat=client.chat
                )
                self.assertEqual(intent, "chat")
                if axis == "scan":
                    self.assertEqual(look, "around")
                    msg, _ = app.execute_look(sim, prompt, sim.frame, look, held)
                    self.assertEqual(len(msg["images"]), 3)
                    np.testing.assert_allclose(sim.views, [45, 0, -45], atol=3)
                    msg["content"] += (
                        " List the three colors from left to right, in order."
                    )
                    speech, moves = Queue(), Queue()
                    app.generate_response(
                        chat,
                        app.initial_messages(),
                        msg,
                        mode,
                        app.Response(1, 0, lambda *_: None, preserve_view=True),
                        speech,
                        moves,
                        model=model,
                    )
                    answer = " ".join(item.value for item in speech.queue)
                    self.assertRegex(answer.lower(), r"red.*green.*blue")
                    continue
                self.assertEqual(look, "none")
                speech, moves = Queue(), Queue()
                response = app.Response(1, 0, lambda *_: None)
                app.generate_response(
                    chat,
                    app.initial_messages(),
                    {"role": "user", "content": prompt},
                    mode,
                    response,
                    speech,
                    moves,
                    model=model,
                )
                self.assertFalse(speech.empty())
                self.assertFalse(moves.empty())
                initial = read_pose(sim)
                samples = []

                def advance(_, samples=samples, sim=sim, initial=initial):
                    samples.append(read_pose(sim) - initial)
                    return False

                while not moves.empty():
                    action = moves.get_nowait().value
                    self.assertIsInstance(action, app.Action)
                    body.perform(
                        action, SimpleNamespace(is_set=lambda: False, wait=advance)
                    )
                sim.settle()
                delta = read_pose(sim) - initial
                if axis == "pitch":
                    self.assertGreater(max(sample[2] for sample in samples), 2)
                    self.assertLess(abs(delta[2]), 2)
                elif axis == "left":
                    self.assertGreater(delta[8], 3)
                    self.assertLess(abs(delta[7]), 1)
                else:
                    self.assertGreater(delta[4], 1)
                self.assertFalse(sim.data.warning.number.any())

    def test_dataset(self):
        model = self.model
        previous = None
        corpus = Path(__file__).parent / "data/movements.jsonl"
        for line in corpus.read_text().splitlines():
            case = json.loads(line)
            if previous != case["sequence"]:
                previous = case["sequence"]
                sim = Sim(model)
                held = Event()
                body = app.Body(sim, held)
            with self.subTest(case=case):
                start = read_pose(sim)
                n = sim.commands
                if "tag" in case:
                    moves = Queue()
                    app.dispatch_buffer(case["tag"], Queue(), moves)
                    body.perform(
                        moves.get_nowait(),
                        SimpleNamespace(is_set=lambda: False, wait=lambda _: False),
                    )
                    sim.settle()
                else:
                    text = "Minerva, " + case["text"]
                    if case.get("reject"):
                        self.assertIsNone(app.direct_request(text))
                        continue
                    with patch("ollama.chat") as chat:
                        intent, _, look = app.classify_request(text)
                        chat.assert_not_called()
                    self.assertEqual(intent, "chat")
                    with body.exclusive():
                        msg, reply = app.execute_look(sim, text, sim.frame, look, held)
                    self.assertIsNotNone(msg, reply)
                    if case.get("blocked"):
                        self.assertEqual(n, sim.commands)
                        self.assertTrue(reply)
                        continue
                    if "views" in case:
                        np.testing.assert_allclose(sim.views, case["views"], atol=3)
                        self.assertEqual(len(set(msg["images"])), 3)
                        self.assertIn("left, center, right", msg["content"])
                self.assertEqual(held.is_set(), not case.get("centered", False))
                self.assertGreater(sim.commands, n)
                self.assertFalse(sim.data.warning.number.any())
                delta = read_pose(sim) - start
                for key, expected in case.get("delta", {}).items():
                    actual = delta[AXES.index(key)]
                    self.assertGreater(actual / expected, 0.35, (key, delta))
                    self.assertAlmostEqual(
                        actual, expected, delta=max(1.5, abs(expected) * 0.35), msg=key
                    )
                for key in case.get("fixed", []):
                    self.assertAlmostEqual(
                        delta[AXES.index(key)], 0, delta=1.5, msg=key
                    )
