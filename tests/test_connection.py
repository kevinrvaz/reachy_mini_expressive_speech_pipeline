import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from expressive_ai.connection import ControlUnavailable, MotionControl
from expressive_ai.rerun.reachy_audio import stream_audio


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.mini = Mock()
        self.old = self.mini.client
        self.old.host, self.old.port = "robot", 8000
        self.old._is_alive = False
        self.old.is_connected.return_value = False
        self.control = MotionControl(self.mini)

    def test_sleep_guard_matches_the_sdk_and_requires_both_signals(self):
        from reachy_mini.reachy_mini import (
            SLEEP_ANTENNAS_JOINT_POSITIONS,
            SLEEP_HEAD_POSE,
        )

        self.assertIsNone(self.control.sleeping())
        self.old._is_alive = True
        self.mini.get_current_head_pose.return_value = SLEEP_HEAD_POSE
        self.mini.get_current_joint_positions.return_value = (
            [0],
            SLEEP_ANTENNAS_JOINT_POSITIONS,
        )
        self.assertTrue(self.control.sleeping())
        self.mini.get_current_joint_positions.return_value = ([0], [0, 0])
        self.assertFalse(self.control.sleeping())
        self.mini.get_current_head_pose.return_value = np.eye(4)
        self.mini.get_current_joint_positions.return_value = (
            [0],
            SLEEP_ANTENNAS_JOINT_POSITIONS,
        )
        self.assertFalse(self.control.sleeping())

    def test_brief_outage_restores_existing_socket_without_replaying_commands(self):
        self.mini.goto_target.side_effect = ConnectionError("lost")
        with self.assertRaises(ControlUnavailable):
            self.control.goto_target(body_yaw=0.1)
        with self.assertRaises(ControlUnavailable):
            self.control.wake_up()
        self.old.is_connected.return_value = True
        self.old._is_alive = True
        self.control._recover(self.old)
        self.assertFalse(self.control.offline.is_set())
        self.mini.wake_up.assert_not_called()
        self.mini.goto_target.assert_called_once()
        self.old.disconnect.assert_not_called()
        self.control.goto_sleep()
        self.mini.goto_sleep.assert_called_once()

    @patch("reachy_mini.io.ws_client.WSClient")
    def test_monitor_replaces_dead_socket_without_touching_webrtc(self, factory):
        restored = Event()
        self.old.disconnect.side_effect = restored.set
        with self.control:
            self.assertTrue(restored.wait(2))
            self.control.wake_up()
        factory.assert_called_once_with("robot", 8000)
        factory.return_value.wait_for_connection.assert_called_once()
        self.assertIs(self.mini.client, factory.return_value)
        self.mini.set_automatic_body_yaw.assert_called_once_with(True)
        self.mini.wake_up.assert_called_once()
        self.assertFalse(self.mini.media.mock_calls)
        self.assertFalse(self.control.worker.is_alive())

    @patch("reachy_mini.io.ws_client.WSClient")
    def test_failed_reconnect_keeps_old_socket_and_closes_candidate(self, factory):
        self.control.offline.set()
        factory.return_value.wait_for_connection.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.control._recover(self.old)
        factory.return_value.disconnect.assert_called_once()
        self.assertIs(self.mini.client, self.old)
        self.assertTrue(self.control.offline.is_set())
        self.old.disconnect.assert_not_called()


class JitterTests(unittest.TestCase):
    def run_stream(self, arrivals, latency, backlog=0):
        media = Mock()
        media.get_input_audio_samplerate.return_value = 16000
        media.get_input_channels.return_value = 2
        decoder = Mock()
        decoder.get_factory.return_value.get_name.return_value = "opusdec"
        media.audio._iterate_gst.return_value = [decoder]
        receiver = media.audio._webrtcbin
        receiver.get_property.return_value = latency
        blocks = [(t, t, np.zeros((320, 2), np.float32)) for t in arrivals]
        module = "expressive_ai.rerun.reachy_audio."
        with (
            patch(module + "_microphone_blocks", return_value=blocks),
            patch(module + "time") as clock,
            patch(module + "log_audio_amplitude"),
            patch(module + "log_audio_segment"),
        ):
            clock.monotonic.side_effect = [t + backlog for t in arrivals[1:]]
            stream_audio(SimpleNamespace(media=media), Mock(), stop=Event())
        media.audio._appsink_audio.set_property.assert_called_once_with("sync", False)
        decoder.set_property.assert_any_call("plc", True)
        decoder.set_property.assert_any_call("use-inband-fec", True)
        return receiver

    def test_repeated_gaps_trigger_only_one_adjustment(self):
        receiver = self.run_stream([0, 0.36, 0.7, 1.1], 10)
        receiver.set_property.assert_called_once_with("latency", 150)

    def test_isolated_gaps_or_slow_processing_leave_buffer_unchanged(self):
        self.run_stream([0, 0.36], 10).set_property.assert_not_called()
        self.run_stream([0, 0.36, 0.7], 250).set_property.assert_not_called()
        self.run_stream([0, 0.36, 0.7], 10, 0.2).set_property.assert_not_called()
