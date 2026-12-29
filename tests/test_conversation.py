import base64
import copy
import unittest
from contextlib import nullcontext
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from reachy_mini.utils import create_head_pose

import expressive_ai as app


class ConversationTest(unittest.TestCase):
    def test_speech_gain_boosts_quiet_samples_and_limits_peaks(self):
        from unittest.mock import Mock
        samples = np.array([-1, -.5, -.1, 0, .1, .5, 1], dtype=np.float32)
        np.testing.assert_array_equal(app.apply_speech_gain(samples, 0), samples)
        mini = Mock()
        mini.media.get_output_audio_samplerate.return_value = 24000
        mini.media.get_output_channels.return_value = 2
        queue = Queue()
        response = app.Response(1, 0, Mock())
        queue.put(app.Job(response, 'Hello'))
        queue.put(app.Job(response, None))
        queue.put(None)
        pipeline = Mock(return_value=[(None, None, samples)])
        with patch.object(app.time, 'sleep'):
            app.speech_generator(queue, mini, pipeline, gain_db=6)
        output = mini.media.push_audio_sample.call_args.args[0]
        self.assertEqual(output.dtype, np.float32)
        self.assertEqual(output.shape, (len(samples), 2))
        np.testing.assert_array_equal(output[:, 0], output[:, 1])
        self.assertAlmostEqual(output[4, 0], .1 * 10 ** .3)
        self.assertTrue(np.all(np.diff(output[:, 0]) > 0))
        self.assertLessEqual(np.abs(output).max(), 1)

    def test_invalid_speech_gain_rejected_before_robot_connection(self):
        for value in ('-1', '13', 'nan', 'inf'):
            with self.subTest(value=value), patch('sys.stderr'), self.assertRaises(SystemExit):
                app.main(['--speech-gain-db', value])

    def test_think_classifier_uses_current_text_and_only_false_or_low(self):
        from unittest.mock import Mock
        for content, expected in [
            ('{"intent":"chat","reasoning":false,"look":"current"}', ('chat', False, 'current')),
            ('{"intent":"chat","reasoning":false,"look":"none"}', ('chat', False, 'none')),
            ('{"intent":"chat","reasoning":true,"look":"left"}', ('chat', 'low', 'left')),
            ('{"intent":"chat","reasoning":false,"look":"around"}', ('chat', False, 'around')),
            ('{"intent":"chat","reasoning":"true","look":"right"}', ('ignore', False, 'none')),
            ('{"intent":"chat","reasoning":false,"look":"spin"}', ('ignore', False, 'none')),
            ('{"look":"left"}', ('ignore', False, 'none')),
            ('[]', ('ignore', False, 'none')),
            ('invalid', ('ignore', False, 'none')),
        ]:
            chat = Mock(return_value=SimpleNamespace(message=SimpleNamespace(content=content)))
            with patch.dict('sys.modules', {'ollama': SimpleNamespace(chat=chat)}):
                self.assertEqual(app.classify_intent('Solve this puzzle'), expected)
            request = chat.call_args.kwargs
            self.assertEqual(len(request['messages']), 2)
            self.assertEqual(request['messages'][1], {'role': 'user', 'content': 'Solve this puzzle'})
            self.assertIs(request['think'], False)
            self.assertFalse(request['stream'])

    def test_think_classifier_failure_defaults_to_false(self):
        from unittest.mock import Mock
        with patch.dict('sys.modules', {'ollama': SimpleNamespace(chat=Mock(side_effect=RuntimeError('Unavailable')))}), self.assertLogs(level='WARNING'):
            self.assertEqual(app.classify_intent('Hello'), ('ignore', False, 'none'))

    def test_voice_classifier_uses_only_current_text_and_valid_intents(self):
        from unittest.mock import Mock
        for content, expected in [
            ('{"intent":"chat"}', 'ignore'),
            ('{"intent":"sleep","reasoning":false,"look":"none"}', 'sleep'),
            ('{"intent":"wake","reasoning":false,"look":"none"}', 'wake'),
            ('{"intent":"ignore"}', 'ignore'),
            ('{"intent":"wake","other":true}', 'ignore'),
            ('{"intent":"unknown"}', 'ignore'),
            ('{"intent":true}', 'ignore'),
            ('[]', 'ignore'),
            ('invalid', 'ignore'),
        ]:
            chat = Mock(return_value=SimpleNamespace(message=SimpleNamespace(content=content)))
            with patch.dict('sys.modules', {'ollama': SimpleNamespace(chat=chat)}):
                self.assertEqual(app.classify_intent('Hey Reachy, look here')[0], expected)
            request = chat.call_args.kwargs
            self.assertEqual(len(request['messages']), 2)
            self.assertEqual(request['messages'][1], {'role': 'user', 'content': 'Hey Reachy, look here'})
            self.assertIn("'Hey Minerva'", request['messages'][0]['content'])
            self.assertFalse(request['think'])
            self.assertFalse(request['stream'])

    def test_fragmented_and_multiple_tag_blocks(self):
        speech, moves = Queue(), Queue()
        with patch('builtins.print'):
            tail = app.dispatch_buffer('<sentence>Hi', speech, moves)
            self.assertTrue(speech.empty())
            tail = app.dispatch_buffer(tail + '!</sentence><emotion>yes1</emotion><sentence>Next.</sentence><emo', speech, moves)
        self.assertEqual([speech.get_nowait(), speech.get_nowait()], ['Hi!', 'Next.'])
        self.assertEqual(moves.get_nowait(), 'yes1')
        self.assertEqual(tail, '<emo')

    def test_side_look_aligns_head_and_body_before_capture(self):
        from unittest.mock import Mock
        for direction, sign in [('left', 1), ('right', -1)]:
            mini = Mock()
            mini.get_pose.side_effect = lambda mini=mini, sign=sign: (mini.goto_target.call_args.kwargs["head"], [sign * np.pi / 4], [0, 0])
            def frame(*, after, mini=mini):
                self.assertEqual(mini.goto_target.call_count, 1)
                return np.zeros((8, 8, 3), dtype=np.uint8)
            off_center = Event()
            message = app.look_and_capture(
                mini, 'What is there?', frame, direction, off_center=off_center
            )
            first, = mini.goto_target.call_args_list
            self.assertAlmostEqual(first.kwargs['body_yaw'], sign * np.pi / 4)
            np.testing.assert_allclose(first.kwargs['head'][:3, 0],
                                       np.array([1, sign, 0]) / np.sqrt(2))
            self.assertTrue(off_center.is_set())
            self.assertEqual(len(message['images']), 1)
            self.assertIn(direction, message['content'])

    def test_only_a_valid_movement_centers_a_held_view(self):
        from unittest.mock import Mock
        mini, emotions = Mock(), Mock()
        emotions.list_moves.return_value = ['yes1', 'thoughtful2']
        off_center, cancelled = Event(), Event()
        off_center.set()
        cancelled.set()

        def play(*items):
            queue = Queue()
            for item in (*items, None):
                queue.put(item)
            app.movement_generator(queue, mini, emotions, off_center)

        play('unknown', ('thoughtful2', cancelled))
        mini.goto_target.assert_not_called()
        self.assertTrue(off_center.is_set())
        play('yes1', 'yes1')
        self.assertEqual([c[0] for c in mini.method_calls],
                         ['goto_target', 'play_move', 'play_move'])
        self.assertEqual(mini.goto_target.call_args.kwargs['body_yaw'], 0)
        self.assertFalse(off_center.is_set())

    def test_interrupted_scan_stops_and_labels_only_captured_views(self):
        from unittest.mock import Mock
        mini = Mock()
        mini.get_pose.side_effect = lambda: (mini.goto_target.call_args.kwargs["head"], [np.pi / 4], [0, 0])
        mini.goto_target.side_effect = [None, RuntimeError('Interrupted')]
        frame = Mock(return_value=np.zeros((8, 8, 3), dtype=np.uint8))
        with self.assertLogs(level='ERROR'):
            message = app.look_and_capture(mini, 'Search', frame, 'around', off_center=Event())
        self.assertEqual(mini.goto_target.call_count, 2)
        self.assertEqual(mini.goto_target.call_args.kwargs['body_yaw'], 0)
        self.assertEqual(len(message['images']), 1)
        self.assertIn('left', message['content'])
        self.assertNotIn('right', message['content'])

    def test_fresh_frame_is_attached_as_jpeg(self):
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        frame[:, :, 2] = 255
        mini = SimpleNamespace(media=SimpleNamespace(get_frame=lambda: frame))
        message = app.camera_message(mini, 'What do you see?')
        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(message['images'][0]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(message['content'], 'What do you see?')
        self.assertGreater(decoded[0, 0, 2], 240)
        self.assertLess(decoded[0, 0, 0], 10)

    def test_unavailable_camera_sends_text_only(self):
        from unittest.mock import Mock
        for getter in [Mock(return_value=None), Mock(side_effect=RuntimeError('Camera offline'))]:
            with patch.object(app.time, 'monotonic', side_effect=[0, 3]), self.assertLogs(level='WARNING'):
                message = app.camera_message(None, 'Hello', getter)
            self.assertEqual(message, {'role': 'user', 'content': 'Hello'})

    def test_failed_camera_encoding_sends_text_only(self):
        for outcome in [{'return_value': (False, None)}, {'side_effect': cv2.error('Bad frame')}]:
            with patch.object(cv2, 'imencode', **outcome), self.assertLogs(level='WARNING'):
                message = app.camera_message(None, 'Hello', lambda: np.zeros((8, 8, 3), dtype=np.uint8))
            self.assertEqual(message, {'role': 'user', 'content': 'Hello'})

    def test_main_streams_vision_into_both_queues_and_shuts_down(self):
        speech, moves, requests = [], [], []
        thinking_events, turns, captures = [], [], []
        class SpyQueue(Queue):
            def put(self, item, *args, **kwargs):
                if isinstance(item, app.Job) and isinstance(item.value, tuple):
                    thinking_events.append(item.value[1])
                return super().put(item, *args, **kwargs)
        class Mini:
            media = SimpleNamespace(get_frame=lambda: np.zeros((8, 8, 3), dtype=np.uint8))
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def get_current_head_pose(self):
                return self.head
            def get_current_joint_positions(self):
                return [np.radians(turns[-1])], [0, 0]
            def goto_target(self, *, head, body_yaw, duration):
                self.head = head
                turns.append(round(np.degrees(body_yaw)))
        def fresh_frame(*, after):
            captures.append(turns[-1])
            return np.zeros((8, 8, 3), dtype=np.uint8)
        def chat(**kwargs):
            requests.append(copy.deepcopy(kwargs))
            if len(requests) == 2:
                for text in ['<sentence>Good', ' ', 'morning</sentence>']:
                    yield SimpleNamespace(message=SimpleNamespace(thinking='', content=text))
                return
            yield SimpleNamespace(message=SimpleNamespace(thinking='Thinking', content=''))
            self.assertEqual(len(thinking_events), 1)
            for thinking, content in [('', ''), (None, None), ('', ' '), ('Still thinking', '')]:
                yield SimpleNamespace(message=SimpleNamespace(thinking=thinking, content=content))
                self.assertFalse(thinking_events[0].is_set())
            yield SimpleNamespace(message=SimpleNamespace(thinking='', content='<sentence>Hello</sentence><emotion>yes1</emotion>'))
            self.assertTrue(thinking_events[0].is_set())
        def drain(queue, mini, resource, output):
            while True:
                item = queue.get()
                queue.task_done()
                if item is None: return
                if item.value is None: continue
                if output is speech: item.response.delivered.append(item.value)
                output.append(item.value[0] if isinstance(item.value, tuple) else item.value)
        modules = {
            'reachy_mini.utils': SimpleNamespace(create_head_pose=create_head_pose),
            'kokoro': SimpleNamespace(KPipeline=lambda **kwargs: object()),
            'ollama': SimpleNamespace(Client=lambda **_: nullcontext(SimpleNamespace(chat=chat))),
            'reachy_mini': SimpleNamespace(ReachyMini=lambda **kwargs: Mini()),
            'reachy_mini.motion.recorded_move': SimpleNamespace(RecordedMoves=lambda name: object()),
        }
        with (
            patch.object(app, 'classify_request', side_effect=[('chat', 'low', 'around'), ('chat', False, 'none')]),
            patch.object(app, 'Queue', SpyQueue),
            patch.object(app, 'live_dashboard', side_effect=lambda mini, **kwargs: nullcontext(fresh_frame)),
            patch.dict('sys.modules', modules),
            patch('builtins.input', side_effect=['Look around', 'Hello', EOFError]),
            patch('builtins.print'),
            patch.object(app, 'speech_generator', side_effect=lambda *args: drain(*args[:3], speech)),
            patch.object(app, 'movement_generator', side_effect=lambda *args: drain(*args[:3], moves)),
            patch.object(app, 'warmup'),
        ):
            app.main(["--text"])
        self.assertEqual(speech, ['Hello', 'Good morning'])
        self.assertEqual(moves, ['thoughtful2', 'yes1'])
        self.assertEqual(requests[0]['model'], 'gemma4:e4b')
        self.assertTrue(requests[0]['stream'])
        self.assertEqual(requests[0]['think'], 'low')
        self.assertEqual(turns, [45, 0, -45])
        self.assertEqual(captures, [45, 0, -45])
        self.assertIn('left, center, right', requests[0]['messages'][-1]['content'])
        self.assertEqual(len(requests[0]['messages'][-1]['images']), 3)
        self.assertTrue(requests[0]['messages'][-1]['images'])
        history = requests[1]['messages']
        self.assertFalse(any('images' in message for message in history))
        self.assertEqual(history[1]['content'], 'Look around')
        self.assertEqual(history[-1]['content'], 'Hello')

    def test_voice_utterance_is_transcribed_and_sent_with_camera(self):
        self.run_voice_utterance(True)

    def test_no_wake_word_accepts_first_unnamed_camera_request(self):
        self.run_voice_utterance(True, no_wake_word=True)

    def test_unaddressed_voice_skips_camera_response_and_resumes_listening(self):
        self.run_voice_utterance(False)

    def test_voice_utterance_reaches_model_when_camera_fails(self):
        self.run_voice_utterance(True, camera_failed=True)

    def test_sleep_silences_chat_until_wake_and_skips_repeated_moves(self):
        self.run_voice_utterance(
            True,
            commands=[
                ('Go to sleep', 'sleep'),
                ('Sleep', 'sleep'),
                ('Hey Mini, hello', 'chat'),
                ('Wake up', 'wake'),
                ('Wake up', 'wake'),
            ],
            expected_actions=['sleep', 'wake'],
        )

    def test_wake_can_be_first_command_after_connecting(self):
        self.run_voice_utterance(
            True, commands=[('Wake up', 'wake')], expected_actions=['wake']
        )

    def test_failed_wake_restores_conversation_and_allows_retry(self):
        for error in (RuntimeError, EOFError):
            for retry in (False, True):
                with self.subTest(error=error, retry=retry), self.assertLogs(level='ERROR'):
                    commands = [('Go to sleep', 'sleep'), ('Wake up', 'wake')]
                    if retry:
                        commands.append(('Wake up', 'wake'))
                    self.run_voice_utterance(
                        True, commands=commands, wake_error=error,
                        expected_actions=[intent for _, intent in commands],
                    )

    def test_voice_classifier_eof_does_not_stop_listening(self):
        with self.assertLogs(level='ERROR'):
            self.run_voice_utterance(True, commands=[('Wake up', EOFError())])

    def run_voice_utterance(self, accepted, camera_failed=False, commands=(),
                            expected_actions=(), wake_error=None, no_wake_word=False):
        from contextlib import contextmanager
        speech, moves, requests, asr_calls = [], [], [], []
        turns = [*commands, ('What do you see?', 'chat' if accepted else 'ignore')]
        transcripts = iter(text for text, _ in turns)
        actions = []
        class UtteranceQueue(Queue):
            consumed = 0
            def get(self, *args, **kwargs):
                if gate[0].is_set():
                    if self.consumed == len(turns):
                        raise KeyboardInterrupt
                    submit[0](np.ones(16000, dtype=np.float32), 123.5)
                    self.consumed += 1
                return super().get(timeout=0.01)
        class Mini:
            media = SimpleNamespace(get_frame=lambda: np.zeros((8, 8, 3), dtype=np.uint8))
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def goto_sleep(self): actions.append('sleep')
            def wake_up(self):
                actions.append('wake')
                if wake_error and actions.count('wake') == 1:
                    raise wake_error('Wake interrupted')
        gate, submit = [], []
        @contextmanager
        def dashboard(mini, *, on_utterance, listening, **kwargs):
            gate.append(listening)
            submit.append(on_utterance)
            kwargs['listener'].ready = UtteranceQueue()
            self.assertFalse(listening.is_set())
            def get_frame(*, after):
                if camera_failed:
                    raise RuntimeError('Camera offline')
                return mini.media.get_frame()
            yield get_frame
        def transcribe(audio, **kwargs):
            self.assertFalse(gate[0].is_set())
            asr_calls.append((audio, kwargs))
            return SimpleNamespace(text=f' {next(transcripts)} ')
        def chat(**kwargs):
            requests.append(copy.deepcopy(kwargs))
            yield SimpleNamespace(message=SimpleNamespace(thinking='', content='<sentence>Hello</sentence><emotion>yes1</emotion>'))
        def drain(queue, mini, resource, output):
            while True:
                item = queue.get()
                queue.task_done()
                if item is None: return
                if output is speech: self.assertFalse(gate[0].is_set())
                if item.value is None: continue
                if output is speech: item.response.delivered.append(item.value)
                output.append(item.value[0] if isinstance(item.value, tuple) else item.value)
        modules = {
            'kokoro': SimpleNamespace(KPipeline=lambda **kwargs: object()),
            'ollama': SimpleNamespace(Client=lambda **_: nullcontext(SimpleNamespace(chat=chat))),
            'reachy_mini': SimpleNamespace(ReachyMini=lambda **kwargs: Mini()),
            'reachy_mini.motion.recorded_move': SimpleNamespace(RecordedMoves=lambda name: object()),
            'mlx_qwen3_asr': SimpleNamespace(transcribe=transcribe),
        }
        def warmup(listener):
            listener.session = SimpleNamespace(transcribe=transcribe)
        results = [intent if isinstance(intent, Exception) else (intent, False, 'current')
                   for _, intent in turns]
        with (
            patch.object(app, 'classify_request', wraps=app.classify_request,
                         side_effect=None if no_wake_word else results) as classify,
            patch.object(app, 'camera_message', wraps=app.camera_message) as camera,
            patch.dict('sys.modules', modules), patch.object(app, 'live_dashboard', dashboard),
            patch.object(app.Listener, 'warmup', warmup), patch.object(app, 'warmup'),
            patch('builtins.print'),
            patch.object(app, 'speech_generator', side_effect=lambda *args: drain(*args[:3], speech)),
            patch.object(app, 'movement_generator', side_effect=lambda *args: drain(*args[:3], moves)),
        ):
            args = ['--no-smart-turn', '--no-barge-in', '--no-streaming-asr']
            if no_wake_word:
                args.append('--no-wake-word')
            app.main(args)
        self.assertEqual(actions, list(expected_actions))
        self.assertEqual([c.args[0] for c in classify.call_args_list], [text for text, _ in turns])
        self.assertEqual(camera.call_count, int(accepted))
        if not accepted:
            camera.assert_not_called()
            self.assertEqual(requests, [])
            self.assertEqual(speech, [])
            self.assertEqual(moves, [])
            return
        self.assertIs(requests[0]['think'], False)
        self.assertEqual(asr_calls[0][1]['language'], 'English')
        self.assertEqual(asr_calls[0][0].shape, (16000,))
        self.assertTrue(requests[0]['messages'][-1]['content'].startswith('What do you see?'))
        if camera_failed:
            self.assertNotIn('images', requests[0]['messages'][-1])
        else:
            self.assertTrue(requests[0]['messages'][-1]['images'])
        self.assertEqual(speech, ['Hello'])
        self.assertEqual(moves, ['yes1'])


    def test_thinking_motion_repeats_and_stops_on_event(self):
        from threading import Event
        stop = Event()
        evaluated, targets = [], []
        def evaluate(at):
            evaluated.append(at)
            return create_head_pose(yaw=at, degrees=False), [0, 0], at
        def target(**kwargs):
            targets.append(kwargs)
            if len(targets) == 3:
                stop.set()
        mini = SimpleNamespace(goto_target=lambda **kwargs: None, set_target=target)
        move = SimpleNamespace(duration=.04, evaluate=evaluate)
        with patch.object(app.time, 'monotonic', side_effect=[10, 10.025, 10.065, 10.105]):
            app.play_thinking_move(mini, move, stop)
        self.assertEqual(len(targets), 3)
        self.assertLess(max(evaluated), move.duration)
        for command in targets:
            self.assertAlmostEqual(command['body_yaw'], .02)

    def test_cancelled_queued_thinking_does_not_start(self):
        from threading import Event
        from unittest.mock import Mock
        stop = Event()
        stop.set()
        mini, move = Mock(), Mock()
        app.play_thinking_move(mini, move, stop)
        mini.goto_target.assert_not_called()
        mini.set_target.assert_not_called()
        move.evaluate.assert_not_called()
