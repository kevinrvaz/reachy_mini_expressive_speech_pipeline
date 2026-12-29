# Reachy Mini AI Assistant

Licensed under the [Apache License 2.0](LICENSE). Bundled Reachy Mini assets retain
their [upstream license and attribution](src/expressive_ai/assets/reachy_mini/NOTICE.md).

Prequisites:-
- Minimum Python 3.12
- Ollama with `gemma4:e4b` (default) or `nemotron-3.5-bolt:e4b` installed
- FFmpeg installed
- uv downloaded and installed - https://docs.astral.sh/uv/
- This project will also download other Deep learning models like kokoro 82M, silero-vad
- Project is dependent on MPS, will be updated later to work with CUDA, etc.
- Teleop with nintendo pro controller for rerun_motor_logs_live.py (Optional)

This project demos an e2e pipeline of Vision + Speech + Language + Motor Control over the Reachy Mini.

Run the assistant from this directory. The two viewers are independent and optional.

| Command | Viewers |
| --- | --- |
| `uv run expressive-ai` | None |
| `uv run expressive-ai --brain` | Live MINERVA Brain in the default browser |
| `uv run expressive-ai --rerun` | Rerun diagnostics |
| `uv run expressive-ai --brain --rerun` | Both |

To prepare the web viewer, run `npm ci` and `npm run build` in the sibling
`../../minerva_brain` checkout. Rebuild after viewer changes. Set
`MINERVA_BRAIN_DIST` to the absolute path of another built `dist` directory
if your checkouts have a different layout. Python serves those files and a
read-only event stream on a temporary port at `127.0.0.1`. The terminal
prints the private session URL if the browser cannot open automatically.
A missing build or unavailable port produces a warning and leaves the
assistant running.

The brain receives stage activity, model timings, accepted requests and
replies, speech levels and robot joint readings. A small in-memory history
lets you inspect recent calls. Raw audio, camera frames, ignored words,
system prompts and hidden reasoning stay out of this stream. Rerun has its
own audio and camera diagnostics when enabled.

**Pause view** and opening a network freeze the display while the assistant
continues listening and responding. **Go live** jumps to the latest snapshot.
The network diagrams use separate teaching examples. Closing the browser
leaves the assistant running. Stop the assistant to close the stream.

Select Nemotron for classification, conversation, motion and vision with
`--llm nemotron-3.5-bolt:e4b`. This leaves the speech recognizer and voice
unchanged. Nemotron uses temperature zero for consistent motion tags.
Reasoning requests enable its full thinking mode, which can delay speech.
During startup, Minerva asks Ollama to process her system prompt while
the other services initialize. The first run can take a few extra seconds
before the listening message appears.

Minerva receives the local date, weekday, time and time zone of the computer
running the assistant with each reply request. The clock refreshes throughout
the conversation, including after midnight.

```sh
uv run --with-requirements cohere.txt expressive-ai --llm nemotron-3.5-bolt:e4b --asr cohere --mic local --voice-effect machine --speech-gain-db 6 --debug-asr
```

Add `--no-wake-word` to speak without saying “Minerva” first.

```sh
uv run expressive-ai --no-wake-word
```

While Minerva is awake and idle, this works from the first request and
after any pause. Try “Look right”, “What do you see?” or “Tell me a story.”
Nearby conversations can also trigger replies or movements. To interrupt
speech, still say “Hey Minerva” or give a direct control command.
Omit the flag to restore the usual name requirement.

If the speaker is already at maximum volume and Minerva sounds quiet, try
`uv run expressive-ai --speech-gain-db 6`. The range is 0–12 dB. The default
of 0 leaves audio unchanged. Positive gain boosts generated speech and
smoothly limits peaks. It leaves the microphone and robot sounds unchanged.

For a GLaDOS-inspired robotic voice, run
`uv run expressive-ai --voice-effect glados --speech-gain-db 6`.
The SciPy vocoder replaces voiced sounds with stepped electronic notes and
keeps consonants clear. Use `--voice-effect machine` for a steady 175 Hz pitch
and slightly slower delivery. This preset adjusts pitch inside Kokoro before
audio synthesis. Use `--voice-effect machine-classic` for the previous vocoder
or omit `--voice-effect` to keep the natural voice.
The preset affects generated speech only and needs no additional model.

In voice mode, say “Go to sleep” or “Wake up” with or without “Hey Minerva”.
Minerva checks for a direct control request and asks the local Ollama
classifier to confirm it. She also checks for the folded sleep pose on
startup and after reconnecting. While asleep, Reachy ignores conversation
but keeps the microphone and transcription running so it can hear
the wake command. After waking, start a new request with “Hey Minerva”
unless you enabled `--no-wake-word`. In `--text` mode, wake a sleeping
robot from the Reachy dashboard before entering your next prompt.

Ordinary chat sends text only. “Minerva, describe what you see in detail”
and “Minerva, what am I holding?” use the current camera angle. To check
again, say “Can you try again?” within 12 seconds of a current-view reply.
Minerva waits for a frame received after the request. A retry never repeats
a physical turn or scan. Conversation history keeps only text from completed
exchanges. When it reaches 48,000 characters, Minerva drops the oldest pairs
and keeps the most recent exchange.
The camera worker keeps receiving fresh frames with either viewer enabled or both off.

Minerva can turn to inspect a direction before answering. Try “Hey Minerva,
what’s on your left?” or “Hey Minerva, look around for my keys.” A scan
captures views at 45° left, straight ahead and 45° right. Minerva holds the last
view through speech and idle time. She centers when starting another animation
or when asked to face forward. Directions are from Minerva’s perspective. These requests also work
in `--text` mode without a greeting.

Try these commands in sequence.

- “Minerva, turn your body left” turns the base and head together by 45°
  from center. “Further left” adds up to 12° per turn, limited to 67°.
- “Minerva, turn your head right” keeps the base in place and aims the head
  14° right relative to the body. “Further right” adds up to 8°, limited to
  22° of neck rotation. “Turn your head to the center” aligns it with the base.
  Try “Look right without moving your body” or “Turn your head right and
  tell me what you see” to inspect a view with the base held still.
- “Minerva, look up” preserves the heading and changes pitch. “Look further”
  continues the last direct adjustment, up to 4° per vertical step.

Minerva checks pose feedback before confirming a turn. A 45° side view
allows up to 8° of error in body and head yaw. Centering keeps a 5° margin.
A partial relative turn requires measured progress in both body and head
yaw. Partial translations retain their direction for the next adjustment.
Minerva never retries an uncertain movement automatically. If a move fails,
give a new direction before saying “move further.”
A named direction like “Minerva, turn more left” received during speech
waits for the reply to finish. Only the latest direction waits. You can
still interrupt or cancel it with “Stop speaking.”
By default, for 12 seconds after a reply, you can
omit the name for short directions, “What do you see?”, and requests such
as “Show me a scared emotion” or “Try simulating anger.” You can start
as soon as playback ends. During speech, start with “Hey Minerva.”

### Scans and relative movements

“Minerva, scan your surroundings” runs a left, center, right sweep. The
controller checks measured yaw and pitch before requesting each fresh frame.
Only captured views are labeled and sent to the vision model. The last
orientation stays held. If a turn stalls, the scan stops. With interruptions
enabled, a confirmed stop cancels the remaining views. A turn already
submitted to the robot can finish before the stop takes effect.

Try these requests after addressing Minerva.

| Request | Expected movement |
| --- | --- |
| Lean forward and tilt your head right | Translate forward 4 mm and roll 5° |
| Move more, move even further | Continue the last movement from the measured pose within limits |
| Center your body | Face forward without requesting a camera image |
| Move both of your antennas | Raise both by up to 15° without commanding a new head or body pose |
| Raise your head | Translate upward without pitching |
| Look up | Pitch upward while retaining a deliberate lean |
| Translate along the y-axis by -3 mm | Shift the head right in the SDK coordinate frame |
| Rotate around z by 10 degrees | Turn the head left relative to the base |
| Body yaw -15 degrees | Rotate the base 15° right from its current heading |
| Raise your left antenna | Adjust just the left antenna |

Translations move the head platform. Reachy Mini has a stationary base.
The SDK axes are x forward, y left and z up at neutral. Rotation about x
is roll, y is pitch and z is yaw. Explicit increments are bounded. When
a combined step reaches a limit, another “move more” stops if one axis
has no remaining travel. A request with no previous direction prompts
for clarification.

## Body language and attention

Add `--no-emotions` to skip emotion selection and keep both antennas still.
Minerva skips loading the recorded expression library, ignores mood changes
and skips the thinking animation. The listening indicator, speech and idle
antenna movements, and explicit antenna commands are disabled. Sleep and wake
leave the antennas in place. Speech, vision, face tracking and head and body
commands remain available. Combine it with `--no-autonomy` to stop background
head and body movements too.

When the microphone detects speech, Minerva quickly wiggles both antennas
until your turn ends. This works from the first utterance, even while she
holds a gaze. The antennas swing up to 5° each way at 2.5 cycles per second.
The indicator stays off during replies and the brief echo guard afterwards.
Sleep, stop and `--no-autonomy` also suppress the indicator. Explicit movements
take priority.

After the first accepted conversation turn or wake command, Minerva can
move while idle, lean toward speech and time small nods to the volume of
outgoing audio. Try “Hey Minerva, tilt your head and raise just your left
antenna” or “Hey Minerva, give me a slow nod.” The model can mix gestures,
individual poses, mood changes and existing recorded expressions. Mood
carries across turns in memory and gradually returns to calm.

Visual attention uses [OpenCV YuNet](https://huggingface.co/opencv/face_detection_yunet)
on local camera frames, sampling up to four times per second. It follows
the largest visible face without identifying anyone and can glance toward
a change in the scene. If the detector download fails, only scene changes
are used. The attention worker sends no images to the conversation model.
Use `--no-face-tracking` to disable visual attention or `--no-autonomy` to
disable all background movements. Explicit gestures and scans remain available.

The movement worker gives recorded movements and explicit gestures priority
over background motion. A deliberate side view stays held during idle time,
speech and thinking. A nod returns to its starting orientation. Sleep suspends
autonomy until wake, and a confirmed stop pauses it until the next request.
When needed, Minerva reduces the amplitude of a recording so its final pose
allows background movement to resume. The thinking loop applies this check
to every frame because speech can start at any point in the gesture.
On the first hardware run, leave space around the head and antennas.

The model can request up to four movement tags per reply. Generated poses
use bounded angles, translations and speeds. An invalid tag is skipped.
The model uses `<motion>` for absolute poses and `<adjust>` for increments.
For example, `<adjust>{"head":{"x":3,"roll":-5}}</adjust>` adds a forward
lean and a left tilt. Completed poses record the direction for “move more.”

### Testing movements without a robot

The [movement dataset](tests/data/movements.jsonl) groups successive
commands by sequence. Each sequence starts from neutral. The
[MuJoCo tests](tests/test_motion_dataset.py) exercise SDK interpolation,
inverse kinematics, measured motion, autonomous tracking, and scan headings.
The tests use transcript text, example model tags, synthetic face positions
and placeholder camera images. Rejection cases check the local parser.
These tests do not evaluate acoustic recognition or the live vision model.

```sh
uv run python -m unittest discover -s tests -p 'test_motion_dataset.py'
```

To include the full cached emotion library and live model tests, start
Ollama locally and run the following command. It uses `gemma4:e4b` by default.
Set `MINERVA_TEST_MODEL=nemotron-3.5-bolt:e4b` to test Nemotron.
The model generates movements for the simulator and sees synthetic color
images. The tests use no physical microphone, camera or motors. Omit
`MINERVA_TEST_OLLAMA=1` to skip live inference.

```sh
HF_HUB_OFFLINE=1 MINERVA_TEST_RECORDINGS=1 MINERVA_TEST_OLLAMA=1 uv run python -m unittest discover -s tests
```

### Testing speech without a microphone or speaker

On Apple Silicon with the models cached, the [spoken turn test](tests/test_spoken_turns.py)
feeds synthetic speech through Silero, Smart Turn and ASR. It checks both
wake-word settings, control commands, multi-sentence playback and recognition
of the Machine voice as echo. It uses an in-memory speaker, so room acoustics
and the robot's network connection still need a hardware test.

```sh
HF_HUB_OFFLINE=1 MINERVA_TEST_AUDIO=1 MINERVA_TEST_OLLAMA=1 \
  uv run python -m unittest discover -s tests -p test_spoken_turns.py

HF_HUB_OFFLINE=1 MINERVA_TEST_AUDIO=1 MINERVA_TEST_OLLAMA=1 \
  MINERVA_TEST_ASR=cohere MINERVA_TEST_MODEL=nemotron-3.5-bolt:e4b \
  uv run --with-requirements cohere.txt python -m unittest discover -s tests -p test_spoken_turns.py
```

## Cohere Transcribe 2.0 on Apple Silicon

Run from the `expressive_ai` directory with the Mac microphone and Machine voice.

```sh
uv run --with-requirements cohere.txt expressive-ai --asr cohere --mic local --voice-effect machine --speech-gain-db 6 --debug-asr
```

This uses the [4-bit MLX conversion](https://huggingface.co/nativ-community/cohere-transcribe-2.0-4bit)
of [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0).
The first run needs access to GitHub and Hugging Face. The weights occupy
about 1.62 GB on disk. Only one ASR model loads. Startup logs show MLX
memory after warmup, excluding Kokoro, Ollama and other non-MLX allocations.
The 256 MiB MLX cache limit applies only to reusable buffers.

Cohere decodes English once per completed utterance, with Smart Turn and
interruptions still available. Omit `--mic local` for the robot microphone.
To compare with Qwen, run the same command without `--with-requirements cohere.txt`
and replace `--asr cohere` with `--asr qwen`.

## Real-time conversation

Run `uv run expressive-ai --voice-effect machine --speech-gain-db 6` and
wait for the listening message. Startup preloads the selected speech recognizer, Kokoro and the selected Ollama model.
The first voice run also downloads Smart Turn v3.2 from
`pipecat-ai/smart-turn-v3`. All speech processing runs locally.

- During playback, begin a new request with “Hey Minerva” or give a direct
  command such as “Stop speaking”, “Go to sleep” or “Wake up”. Minerva
  waits for a final transcript and intent confirmation before interrupting.
  Background speech alone does not cancel a reply. Only fully delivered
  sentences are added to conversation history.
- Smart Turn checks a pause after about 250 ms, or 480 ms after a short
  burst like “Hey” to allow time for the name. If the utterance sounds
  incomplete or the model is unavailable, Minerva waits for
  `--vad-silence-seconds` (1.5 by default). Resuming speech restarts the timer.
- WebRTC echo cancellation uses the robot’s 16 kHz output as a reference.
  If initialization or processing fails, listening pauses during replies.
  Speech recognition failures during streaming fall back to whole utterances.
- An empty or failed first synthesis chunk gets one retry. Once playback
  starts for that sentence, Minerva skips any failed remainder to avoid
  repeating speech.
- Use `--no-smart-turn`, `--no-streaming-asr` or `--no-barge-in` independently
  to disable early turn detection, incremental transcription or interruptions.

While idle, Minerva accepts “Hey Minerva” or just “Minerva” as a standalone
greeting. A clear “Hey Minerva” followed by a request still reaches chat if
the intent model rejects it or fails. Corrections for misheard greetings
only apply while idle. During playback, use the full greeting or a direct
control command.
Qwen transcribes requests under four seconds in one pass without a text
prompt. Longer requests use streaming by default. If speech seems to be missed, add `--debug-asr` to
compare captured audio duration with the microphone timeline. A large gap
can indicate delayed or missing audio. For a stationary camera request, look
for `Request route look=current images=1 reasoning=False`. A count of zero
with `look=current` means the camera did not supply a usable frame.
After each reply, the debug log shows
how many speech blocks were queued, how many finished software playback
and whether the reply was cancelled. These counts cannot confirm sound
at the physical speaker. This also prints microphone peaks
every five seconds and every recognized transcript,
including background speech, to the terminal. Leave this flag off for
normal use. While asleep, Minerva still needs a “Wake up” command.

The playback worker waits for the WebRTC sender and primes it with 200 ms
of silence in the background. If a reply is ready first, its audio waits up
to five seconds for the sender. The log reports `WebRTC speaker primed` after
the SDK accepts the silent buffer. This confirms local submission only.

The Rerun conversation latency chart reports milliseconds. Endpoint time is
the captured silence. ASR finalization, classification and first model token
are individual stage times. The `tts_compute` metric measures the time from
starting Kokoro to preparing the first audio buffer. First synthesis and first audio are measured from
the estimated end of user speech. The sentence gap measures sender underrun
between segments, excluding pauses encoded in the audio. Interruption time
runs from confirmation to the SDK flush. Speaker and network latency beyond
the sender require a recording at the robot.

### Using the computer microphone

If the robot’s microphone timeline shows gaps or words keep disappearing,
try the computer’s default input with the same local models and robot speaker.

```sh
uv run expressive-ai --mic local --voice-effect machine --speech-gain-db 6 --debug-asr
```

On macOS, select the intended input in Sound settings and allow microphone
access for the terminal if prompted. This option uses the computer microphone
for all speech detection and recognition, including interruptions. Reachy’s
camera and controls still require a working connection. Omit `--mic local`
to return to the robot microphone.

### Network recovery

If microphone or camera capture raises an error, the capture worker clears the
unfinished utterance or stale frame and restarts that worker. A microphone
stall of 1.5 seconds also clears partial speech and the listening indicator.
With `--mic local`, five seconds without audio buffers triggers a restart of
the local input. Quiet audio still supplies buffers and keeps the input open.
Short timing corrections on a live 16 kHz feed keep the utterance intact.

For a direct request like “Minerva, look towards your right,” Minerva waits
up to four seconds for a control link before sending the turn. A direct turn
skips camera capture and model generation. A visual question still uses the
camera. If the acknowledgement is lost, Minerva reports the uncertainty and
does not resend the turn. Background motion pauses during a control outage.

If Reachy stops sending control heartbeats, Minerva checks the existing
connection before reconnecting the control socket in the background. Audio
and video keep their own WebRTC session. Recorded gestures wait up to four
seconds for control and can resume from the interrupted frame after a brief
outage. A lost acknowledgement on the initial transition aborts playback.
Minerva checks recorded poses against the simulated joint limits before
playing them and reduces head movement when needed, preserving the timing
and antenna motion.
Repeat a failed sleep or wake request after the control link recovers.

The WebRTC receiver pulls decoded audio immediately and enables Opus
packet loss concealment and forward error correction where supported.
With the current SDK, two microphone timing resets less than five seconds
apart and under 50 ms of processing backlog on the second reset trigger a
one-time increase of the shared WebRTC jitter buffer to at least 150 ms.
This trades some audio and video latency for tolerance of late packets.
Repeated gaps alongside camera stalls may indicate network or robot-side
problems. A missing local USB device only affects the SDK's local direction
sensor when using network audio.

Use `--rerun` to open the live Rerun dashboard.

![Reachy Mini live dashboard in Rerun](docs/images/rerun-dashboard.png)

This project also contains some rerun components which can be run from rerun directory.
The controller.py script works in union with rerun_motor_logs_live.py to gain interactive motor control via a nintendo pro controller.

