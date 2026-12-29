import argparse
import base64
import json
import logging
import os
import re
import sys
import sysconfig
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from functools import partial
from math import isfinite, nextafter, radians
from pathlib import Path
from queue import Empty, Queue
from string import Template

import cv2

from . import brain
from .body import (
    ADDRESS,
    ANTENNA_AXES,
    Action,
    Body,
    GazeUnconfirmed,
    adjust_gaze,
    apply_step,
    checked_recording,
    direct_request,
    direct_turn,
    expression_request,
    requested_axes,
    requested_expression,
    verify_gaze,
)
from .connection import ControlUnavailable, MotionControl
from .listening import (
    CONTROL_REQUEST,
    FULL_GREETING,
    Echo,
    Listener,
    SmartTurn,
    optional,
    view_retry,
)
from .motion_requests import PoseStep
from .playback import Job, Response, speech_generator
from .playback import apply_speech_gain as apply_speech_gain
from .rerun import ReachyMiniView
from .rerun.dashboard import Latency, live_dashboard

LOGGER = logging.getLogger(__name__)

__all__ = ["ReachyMiniView"]
DEFAULT_LLM = "gemma4:e4b"
NEMOTRON = "nemotron-3.5-bolt:e4b"
ASSETS = Path(__file__).resolve().parent / "assets" / "conversation"
LOCAL_TIME_LABEL = "\nCurrent local date and time: "


def with_current_time(messages):
    """Refresh the clock for one Ollama request without changing stored history."""
    if not messages or messages[0].get("role") != "system":
        return messages
    system = messages[0]
    # Keep the changing part last so Ollama can reuse the long prompt prefix.
    prompt = system["content"].partition(LOCAL_TIME_LABEL)[0]
    now = datetime.now().astimezone()
    stamp = now.strftime("%A, %B %d, %Y at %I:%M:%S %p %Z (UTC%:z)")
    return [{**system, "content": prompt + LOCAL_TIME_LABEL + stamp}, *messages[1:]]


def initial_messages(*, emotions_enabled=True):
    prompt = Template((ASSETS / "system-prompt.md").read_text())
    expressions = (
        (ASSETS / "expressions.md").read_text().strip()
        if emotions_enabled
        else "Emotion animations, moods and antenna movement are disabled for this session. "
        "If asked for one, say 'That feature is turned off for this session.' Only use movement tags "
        "for requested head or body movements."
    )
    return with_current_time(
        [{"role": "system", "content": prompt.substitute(expressions=expressions)}]
    )


def remember_reply(messages, prompt, delivered):
    """Retain whole spoken exchanges without growing every Ollama request forever."""
    if not delivered:
        return
    messages.extend(
        [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": "".join(
                    f"<sentence>{line}</sentence>" for line in delivered
                ),
            },
        ]
    )
    # Leave space for the system prompt, images and the reply. Keep the latest pair.
    size = sum(len(message["content"]) for message in messages[1:])
    while len(messages) > 3 and size > 48000:
        size -= len(messages[1]["content"]) + len(messages[2]["content"])
        del messages[1:3]
    brain.mark(
        "memory", "Remember spoken reply", "speaker>memory",
        output=f"{len(delivered)} delivered · {len(messages) // 2} exchanges retained",
    )


def camera_message(mini, prompt, get_frame=None, *, cancel=None):
    message = {"role": "user", "content": prompt}
    try:
        get_frame = get_frame or mini.media.get_frame
        deadline = time.monotonic() + 2
        while True:
            if cancel is not None and cancel.is_set():
                return message
            frame = get_frame()
            if frame is not None:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("No camera frame available")
            if cancel is not None:
                cancel.wait(0.05)
            else:
                time.sleep(0.05)
        success, encoded_image = cv2.imencode(".jpg", frame)
        if not success:
            raise RuntimeError("Could not encode camera frame")
        message["images"] = [base64.b64encode(encoded_image).decode("utf-8")]
    except Exception as error:
        LOGGER.warning("Sending prompt without camera image: %s", error, exc_info=True)
    return message


def current_view_message(mini, prompt, get_frame, *, cancel=None):
    """Sample the live feed at the held angle, including on a retry."""
    requested = time.monotonic()
    with brain.span("camera", "Sample current view", "intent>camera") as capture:
        message = camera_message(
            mini, prompt, lambda: get_frame(after=requested), cancel=cancel
        )
        capture["output"] = "Fresh view" if message.get("images") else "No fresh view"
        if not message.get("images"):
            capture["status"] = "cancelled" if cancel and cancel.is_set() else "failed"
    if message.get("images"):
        message["content"] += "\n[Current view from your camera.]"
    else:
        message["content"] += (
            "\n[No live view available. Say you couldn't get a fresh view.]"
        )
    return message


# Absolute angles from Minerva's perspective. Never pass model-generated angles
# to the motors. Matching head and body yaw keeps the neck facing forward.
LOOK_YAW = {"left": 45, "center": 0, "right": -45}
LOOK_OPTIONS = ["none", "current", "self", *LOOK_YAW, "up", "down", "around"]


def turn_to(mini, direction, off_center):
    from reachy_mini.utils import create_head_pose

    if direction not in LOOK_YAW:
        if not adjust_gaze(mini, direction):
            return False
        off_center.set()
        return True
    yaw = radians(LOOK_YAW[direction])
    mini.goto_target(
        head=create_head_pose(yaw=yaw, degrees=False), body_yaw=yaw, duration=1.2
    )
    angle = LOOK_YAW[direction]
    # A side view still covers its intended sector when the base settles
    # 6–7 degrees short. Keep the tighter check at center.
    margin = 8 if angle else 5
    verify_gaze(mini, [angle, angle, 0], [margin, margin, 5])
    if direction == "center":
        off_center.clear()
    else:
        off_center.set()
    return True


def look_and_capture(mini, prompt, get_frame, look, *, off_center, cancel=None):
    directions = ("left", "center", "right") if look == "around" else (look,)
    images, views = [], []
    try:
        for direction in directions:
            if cancel is not None and cancel.is_set():
                break
            mini.last_gaze = None
            with brain.span(
                "motion", "Aim camera", "intent>motion", "motion>robot", "robot>motion",
                detail=direction,
            ):
                if not turn_to(mini, direction, off_center):
                    raise GazeUnconfirmed("Could not reach the requested view")
            mini.last_gaze = direction
            # Allow the camera stream to catch up after the SDK move completes.
            after = time.monotonic() + 0.15
            with brain.span("camera", "Capture view", "motion>camera", detail=direction) as capture:
                view = camera_message(
                    mini, prompt, lambda after=after: get_frame(after=after), cancel=cancel
                )
                capture["output"] = "Fresh view" if view.get("images") else "No fresh view"
                if not view.get("images"):
                    capture["status"] = "cancelled" if cancel and cancel.is_set() else "failed"
            if view.get("images"):
                images.extend(view["images"])
                views.append(direction.removeprefix("head_").removeprefix("more_"))
    except Exception:
        if not images:
            raise
        LOGGER.exception("Scan interrupted after %s", views)
        prompt += "\n[Scan interrupted. Only report the captured views.]"

    if not images:
        return {"role": "user", "content": prompt + "\n[No new view available.]"}
    return {
        "role": "user",
        "content": prompt
        + f"\n[New views from your perspective, in order: {', '.join(views)}.]",
        "images": images,
    }


def execute_look(control, prompt, get_frame, look, off_center, *, cancel=None):
    """Return either a view for the vision model or a spoken acknowledgement."""
    try:
        if not control.wait_ready(cancel=cancel):
            return None, None
        if isinstance(look, PoseStep) or direct_turn(prompt, typed=True) == look:
            message = {"role": "user", "content": prompt}
            if look == "behind":
                return (
                    message,
                    "I can't turn my head all the way behind me. I can look left or right.",
                )
            if look == "ask_direction":
                return message, "Which direction should I turn?"
            previous = control.last_gaze if off_center.is_set() else None
            if look == "continue_turn" and isinstance(previous, PoseStep):
                look = previous
            if isinstance(look, PoseStep):
                with brain.span("motion", "Adjust pose", "intent>motion", "motion>robot", "robot>motion"):
                    return message, apply_step(control, look, off_center, cancel=cancel)
            if isinstance(previous, PoseStep):
                # An explicit angle or model tag can also leave just the neck turned.
                neck = "yaw" in previous.changes and "body_yaw" not in previous.changes
                if neck and look in ("more_left", "more_right"):
                    look = "head_" + look
                previous = None
            if look == "continue_turn":
                if not previous or previous.endswith("center"):
                    return message, "Which direction should I turn?"
                look = "more_" + previous.removeprefix("head_")
            if (
                look in ("more_left", "more_right")
                and previous
                and previous.startswith("head_")
            ):
                look = "head_" + look
            look = look.removeprefix("body_")
            with brain.span(
                "motion", "Turn to request", "intent>motion", "motion>robot", "robot>motion", detail=look
            ):
                if not turn_to(control, look, off_center):
                    return message, "That's as far as I can look in that direction."
            control.last_gaze = look.replace("more_", "")
            direction = control.last_gaze.removeprefix("head_")
            if direction == "center":
                direction = "straight ahead"
            elif direction in ("left", "right"):
                direction = f"to my {direction}"
            further = "further " if "more_" in look else ""
            return message, f"I'm looking {further}{direction}."
        control.last_gaze = None
        return look_and_capture(
            control, prompt, get_frame, look, off_center=off_center, cancel=cancel
        ), None
    except GazeUnconfirmed as error:
        control.last_gaze = None
        LOGGER.warning("Gaze feedback: %s", error)
        return None, "I couldn't confirm that I moved."
    except ControlUnavailable as error:
        control.last_gaze = None
        LOGGER.warning("Turn unconfirmed: %s", error)
        return None, "I lost my control connection, so I can't confirm the turn."
    except Exception:
        control.last_gaze = None
        LOGGER.exception("Look movement failed")
        return None, "I couldn't complete that turn."


_REPLY_TAG = re.compile(
    r"<(sentence|emotion|gesture|motion|adjust|mood)>|"
    r"<(?:think|thinking|analysis)(?:\s[^>]*)?>|```|`",
    re.IGNORECASE,
)
_PRIVATE_TAG = re.compile(r"<(/?)(think|thinking|analysis)(?:\s[^>]*)?>", re.IGNORECASE)
_SENTENCE_BREAK = re.compile(
    r"(?<!\bMr\.)(?<!\bDr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+"
)


def private_end(text):
    """Wait for the outer reasoning block, including any nested private tags."""
    stack = []
    for match in _PRIVATE_TAG.finditer(text):
        name = match[2].lower()
        if not match[1]:
            stack.append(name)
        elif not stack or stack.pop() != name:
            return None
        elif not stack:
            return match.end()
    return None


def dispatch_buffer(
    message_buffer, speech_queue, movement_queue, response=None, *, final=False
):
    """Stream completed tags immediately and retain spoken prose between tags."""
    while message_buffer:
        opening = _REPLY_TAG.search(message_buffer)
        if opening is None or opening.start():
            end = opening.start() if opening else len(message_buffer)
            # Untagged prose also streams. Wait for whitespace so a decimal or
            # an incomplete tag split across chunks cannot finish a sentence.
            boundary = _SENTENCE_BREAK.search(message_buffer, 0, end)
            if boundary:
                end = boundary.end()
            elif opening is None and not final:
                return message_buffer
            tag = "sentence"
            extracted, message_buffer = message_buffer[:end], message_buffer[end:]
            extracted = extracted.rstrip().removesuffix("</sentence>")
        elif opening[0].startswith("`"):
            # Wait for all three possible backticks before choosing the delimiter.
            if not final and message_buffer in ("`", "``"):
                return message_buffer
            end = message_buffer.find(opening[0], opening.end())
            if end < 0:
                return "" if final else message_buffer
            message_buffer = message_buffer[end + len(opening[0]) :]
            continue
        elif opening[1] is None:
            end = private_end(message_buffer)
            if end is None:
                return "" if final else message_buffer
            message_buffer = message_buffer[end:]
            continue
        else:
            tag = opening[1].lower()
            next_tag = _REPLY_TAG.search(message_buffer, opening.end())
            close = re.search(f"</{tag}>", message_buffer, re.IGNORECASE)
            if close and (not next_tag or close.start() < next_tag.start()):
                extracted = message_buffer[opening.end() : close.start()]
                message_buffer = message_buffer[close.end() :]
            elif next_tag or final:
                # Recover an unclosed sentence, but never execute partial controls.
                end = next_tag.start() if next_tag else len(message_buffer)
                extracted = message_buffer[opening.end() : end]
                message_buffer = message_buffer[end:]
                if tag != "sentence":
                    continue
            else:
                return message_buffer
        if final and tag == "sentence":
            extracted = re.sub(r"</?[a-zA-Z]*$", "", extracted)
        extracted = extracted.strip()
        if not extracted:
            continue
        if tag == "sentence":
            # Do not send raw control markup, hidden reasoning or JSON to TTS.
            if re.search(r"</?[a-zA-Z]|[{}]|```", extracted):
                continue
            queue = speech_queue
            if response:
                response.queued_sentences += 1
                brain.update_turn(response.turn_id, reply=extracted)
        else:
            queue = movement_queue
            if response and response.motion_count >= 4:
                continue
            if (
                response
                and not response.emotions_enabled
                and tag in ("emotion", "mood")
            ):
                continue
            # A full-body recording immediately after a pose undoes the request.
            if (
                response
                and tag == "emotion"
                and response.last_motion_tag in ("motion", "adjust")
            ):
                continue
            if tag != "emotion":
                try:
                    extracted = Action.parse(tag, extracted)
                except ValueError:
                    LOGGER.warning("Ignored invalid %s tag", tag)
                    continue
                if response and not response.emotions_enabled:
                    extracted = extracted.without_antennas()
                    if extracted is None:
                        continue
            if response:
                response.motion_count += 1
                response.last_motion_tag = tag
        print(f"Extracted {tag}: {extracted}")
        queue.put(Job(response, extracted) if response else extracted)
    return ""


def movement_end(move):
    # RecordedMove.duration is derived from sample count. The SDK rejects
    # evaluation at or beyond the recording's last timestamp.
    timestamps = getattr(move, "timestamps", None)
    return (
        min(move.duration, timestamps[-1]) if timestamps is not None else move.duration
    )


def play_thinking_move(mini, move, stop):
    # Use an interruptible loop instead of cancel_move(), which also stops audio.
    if stop.is_set():
        return
    duration = movement_end(move)
    frames = checked_recording(move, nextafter(duration, 0.0), "thinking", loop=True)
    if stop.is_set():
        return
    head, antennas, body_yaw = frames[0]
    mini.goto_target(head=head, antennas=antennas, body_yaw=body_yaw, duration=1.0)
    started = time.monotonic()
    while not stop.is_set():
        t = (time.monotonic() - started) % duration
        head, antennas, body_yaw = frames[int(t * 50)]
        mini.set_target(head=head, antennas=antennas, body_yaw=body_yaw)
        stop.wait(0.02)


def play_recording(control, move, response, held, name):
    """Pause the motion clock over a brief outage. Never restart a recording."""
    cancel = response.cancelled
    last_sample = nextafter(movement_end(move), 0.0)
    frames = checked_recording(move, last_sample, name)
    if not control.wait_ready(cancel=cancel) or cancel.is_set():
        return
    head, antennas, yaw = frames[0]
    # One transition from the held view straight to the first recorded pose.
    control.goto_target(
        head=head,
        antennas=antennas,
        body_yaw=yaw,
        duration=1.5 if held.is_set() else 1.0,
    )
    held.clear()
    control.last_gaze = None
    start = time.monotonic()
    while not cancel.is_set():
        t = min(time.monotonic() - start, last_sample)
        head, antennas, yaw = frames[-1] if t >= last_sample else frames[int(t * 50)]
        try:
            control.set_target(head=head, antennas=antennas, body_yaw=yaw)
        except ControlUnavailable:
            # set_target is an absolute pose. Rejoin the same frame smoothly,
            # even if the heartbeat dropped immediately before the send.
            paused = time.monotonic()
            LOGGER.warning("Pausing %s at %.2fs for robot control", name, t)
            if not control.wait_ready(cancel=cancel) or cancel.is_set():
                return
            control.goto_target(
                head=head, antennas=antennas, body_yaw=yaw, duration=0.5
            )
            start += time.monotonic() - paused
        if not response.motion_started:
            response.motion_started = True
            response.motion_ready.set()
        if t >= last_sample:
            LOGGER.info("Completed recorded movement %s", name)
            break
        cancel.wait(0.02)


def movement_generator(movement_queue: Queue, mini, emotions, off_center, body=None):
    from reachy_mini.utils import create_head_pose

    body = body or Body(mini, off_center, autonomy=False)
    if emotions is not None:
        print(f"{len(emotions.list_moves())} emotions available:")
    while True:
        try:
            movement = movement_queue.get(timeout=0.04 if body.autonomy else None)
        except Empty:
            with body.lock:
                try:
                    body.tick(time.monotonic())
                except ControlUnavailable:
                    body.pose = None
                    body.retry_at = time.monotonic() + 0.25
                except Exception as exc:
                    body.pose = None
                    body.retry_at = time.monotonic() + 3
                    LOGGER.warning("Background motion paused: %s", exc, exc_info=True)
            continue
        response = None
        try:
            if movement is None:
                print("Terminating movement gen")
                break
            if isinstance(movement, Job):
                response, movement = movement.response, movement.value
                brain.set_turn(response.turn_id)
                if response.cancelled.is_set() or response.preserve_view:
                    continue
                axes = response.motion_axes
                if axes is not None:
                    # A recording (including the thinking loop) can turn the base.
                    if not isinstance(movement, Action):
                        continue
                    if movement.kind == "gesture" and "yaw" not in axes:
                        continue
                    if movement.kind in ("motion", "adjust"):
                        constrained = {
                            k: v for k, v in movement.value.items() if k in axes
                        }
                        if not constrained:
                            continue
                        movement = Action(movement.kind, constrained, movement.duration)
            if isinstance(movement, Action):
                if (
                    response
                    and movement.kind != "mood"
                    and not mini.wait_ready(cancel=response.cancelled)
                ):
                    continue
                links = ["llm>motion"]
                if movement.kind != "mood":
                    links.append("motion>robot")
                with brain.span("motion", "Perform action", *links, detail=movement.kind) as action:
                    body.perform(
                        movement, response.cancelled if response else threading.Event()
                    )
                    if response and response.cancelled.is_set():
                        action["status"] = "cancelled"
                continue
            if emotions is None:
                continue
            name, stop = movement if isinstance(movement, tuple) else (movement, None)
            if name not in emotions.list_moves() or (
                stop is not None and stop.is_set()
            ):
                continue
            if stop is not None and off_center.is_set():
                continue
            source = "intent" if response and response.direct_expression else "llm"
            with brain.span("motion", "Play expression", source + ">motion", "motion>robot", detail=name) as action:
                move = emotions.get(name)
                body.pose = None
                body.sense(name)
                if response is not None and stop is None:
                    play_recording(mini, move, response, off_center, name)
                    if response.cancelled.is_set():
                        action["status"] = "cancelled"
                    continue
                if off_center.is_set():
                    mini.goto_target(head=create_head_pose(), body_yaw=0.0, duration=1.2)
                    off_center.clear()
                if stop is not None:
                    play_thinking_move(mini, move, stop)
                else:
                    mini.play_move(move, initial_goto_duration=1.0, sound=False)
        except ControlUnavailable:
            body.pose = None
            LOGGER.warning("Skipped gesture after control connection loss")
        except Exception:
            body.pose = None
            LOGGER.exception("Movement failed")
        finally:
            if response is not None:
                response.motion_ready.set()
            movement_queue.task_done()


def discussing_action(text):
    """Keep quoted instructions, negations and hypothetical moves out of motor control."""
    prompt = ADDRESS.sub("", text.strip()).casefold()
    return bool(
        re.search(
            r"\b(?:look|turn|move|scan|rotate|tilt|lean|nod|pitch|yaw|raise|lower|wake|sleep|stop|gesture|dance)\b",
            prompt,
        )
        and re.search(
            r"\b(?:(?<!as )if (?:i|you)|what if|never|not|don['’]t|would happen|quote|"
            r"repeat (?:the |these )?words|pretend to|instead of|without moving)\b|"
            r"(?:^|\s)[\"“‘'](?:please )?(?:look|turn|move|scan|rotate|raise|lower|go|wake|stop)\b",
            prompt,
        )
    )


def classify_request(
    text, *, typed=False, require_name=True, model=DEFAULT_LLM, chat=None
):
    require_name = require_name and not typed
    text = text.strip()
    control = CONTROL_REQUEST.fullmatch(ADDRESS.sub("", text))
    if require_name and not ADDRESS.match(text) and not control:
        return "ignore", False, "none"
    direction = direct_request(text, allow_bare=not require_name)
    if direction:
        return "chat", False, direction
    if (
        not typed
        and re.match(
            r"^(?:i|we|he|she|they|you) (?:told|asked|heard|said)\b",
            text,
            re.IGNORECASE,
        )
        and (
            require_name
            or re.search(r"\b(?:stop|sleep|wake|quiet)\b", text, re.IGNORECASE)
        )
    ):
        # Reported commands such as "I told Minerva to stop" aren't controls.
        return "ignore", False, "none"
    if re.fullmatch(
        r"(?:(?:(?:hey|hi|hello)[\W_]+)?minerva\b[\W_]*)+"
        r"(?:can you hear me|(?:can you tell me )?what (?:does your name stand for|is your name))?[.!?]*",
        text,
        re.IGNORECASE,
    ):
        return "chat", False, "none"

    intent, mode, look = classify_intent(
        text, typed=typed, require_name=require_name, model=model, chat=chat
    )
    if intent in ("sleep", "wake", "stop"):
        if control and control.lastgroup == intent:
            return intent, False, "none"
        return ("ignore" if require_name else "chat"), False, "none"
    if require_name and not ADDRESS.match(text):
        return "ignore", False, "none"
    if discussing_action(text) or (requested_axes(text) and look != "current"):
        look = "none"
    return intent, mode, look


def classify_intent(
    text, *, typed=False, require_name=True, model=DEFAULT_LLM, chat=None
):
    # A clear vocative establishes the addressee locally. The model still
    # decides control intent, reasoning and vision. A rejected classification
    # may only fall back to text chat, never to a movement or control action.
    addressed = bool(
        not require_name
        or FULL_GREETING.match(text)
        or re.match(r"^(?:hi|hello)[\W_]+minerva\b", text, re.IGNORECASE)
        or re.match(
            r"^minerva(?:[,.!?:-]|$|\s+(?:can|could|would|will|what|why|when|"
            r"where|how|please|tell|show|do|are)\b)",
            text,
            re.IGNORECASE,
        )
    )
    fallback = ("chat" if addressed else "ignore"), False, "none"
    intents = ["chat"] if typed else ["ignore", "chat", "stop", "sleep", "wake"]
    rules = Template((ASSETS / "classifier-prompt.md").read_text()).substitute(
        address_rule=(
            "direct address starting with 'Minerva', 'Hey Minerva', 'Hi Minerva' or 'Hello Minerva'. Ignore punctuation."
            if require_name
            else "all ordinary conversation, questions and requests. No name or greeting is required."
        ),
        question_intent="ignore" if require_name else "chat",
    )
    if typed:
        rules += "Typed input is always chat, even without a greeting. Use the same look and reasoning rules."
    try:
        if chat is None:
            from ollama import chat

        with brain.span(
            "intent", "Classify request", "intent>llm", "llm>intent",
            model=model, detail=f"{len(text)} characters",
        ) as call:
            response = chat(
                model=model,
                messages=[
                    {"role": "system", "content": rules},
                    {"role": "user", "content": text},
                ],
                format={
                    "type": "object",
                    "properties": {
                        "intent": {"type": "string", "enum": intents},
                        "reasoning": {"type": "boolean"},
                        "look": {"type": "string", "enum": LOOK_OPTIONS},
                    },
                    "required": ["intent", "reasoning", "look"],
                    "additionalProperties": False,
                },
                options={"temperature": 0, "num_predict": 64},
                keep_alive="5m",
                stream=False,
                think=False,
            )
            result = json.loads(response.message.content)
            if (
                not isinstance(result, dict)
                or set(result) != {"intent", "reasoning", "look"}
                or result["intent"] not in intents
                or not isinstance(result["reasoning"], bool)
                or result["look"] not in LOOK_OPTIONS
            ):
                raise ValueError("Invalid request classification")
            call["output"] = f"{result['intent']} · view {result['look']}"
        if result["intent"] == "ignore":
            return fallback
        look = result["look"]
        # A body-part direction must not start a camera sweep or turn the base.
        if re.search(
            r"\b(?:antennas?|antennae|lean|nod|tilt|roll|pitch)\b", text, re.IGNORECASE
        ) and not re.search(
            r"\b(?:see|look|scan|inspect|find|search|show me what|camera|describe)\b",
            text,
            re.IGNORECASE,
        ):
            look = "none"
        return result["intent"], "low" if result["reasoning"] else False, look
    except (ValueError, TypeError, AttributeError) as error:
        LOGGER.warning("Invalid request classification: %s", error)
    except Exception:
        LOGGER.exception("Request classifier unavailable")
    return fallback


def generate_response(
    chat, messages, user_message, mode, response, speech, moves, *, model=DEFAULT_LLM
):
    buffer = ""
    first = True
    thinking = False
    started = time.monotonic()
    images = len(user_message.get("images", ()))
    links = ["intent>llm"]
    if len(messages) > 1:
        links.append("memory>llm")
    if images:
        links.append("vision>llm")
        if response.view_source != "self":
            links.append("camera>vision")
    detail = f"{len(messages) // 2} prior exchanges · {images} images"
    if images and response.view_source == "self":
        detail += " (reference photo)"
    with brain.span(
        "llm", "Multimodal reply" if images else "Generate reply",
        *links, model=model, detail=detail,
    ) as call:
        stream = chat(
            model=model,
            messages=[*with_current_time(messages), user_message],
            keep_alive="5m",
            stream=True,
            think=bool(mode) if model == NEMOTRON else mode,
            **({"options": {"temperature": 0}} if model == NEMOTRON else {}),
        )
        try:
            for chunk in stream:
                if response.cancelled.is_set():
                    break
                if first:
                    response.metric("first_token", started)
                    first = False
                if response.emotions_enabled and chunk.message.thinking and not thinking:
                    moves.put(Job(response, ("thoughtful2", response.thinking_stop)))
                    thinking = True
                content = chunk.message.content
                if content and (buffer or content.strip()):
                    response.thinking_stop.set()
                    buffer = dispatch_buffer(buffer + content, speech, moves, response)
            if buffer and not response.cancelled.is_set():
                dispatch_buffer(buffer, speech, moves, response, final=True)
        finally:
            response.thinking_stop.set()
            if hasattr(stream, "close"):
                stream.close()
        call["output"] = f"{response.queued_sentences} sentences · {response.motion_count} actions"
        if response.cancelled.is_set():
            call["status"] = "cancelled"


def warmup(pipeline, effect, chat, *, model=DEFAULT_LLM, messages=None):
    # An empty request loads weights but leaves thousands of system tokens
    # to process after the first greeting. Discard this single token entirely.
    chat(
        model=model,
        messages=with_current_time(messages)
        if messages is not None
        else initial_messages(),
        options={"num_predict": 1},
        keep_alive="5m",
        stream=False,
        think=False,
    )
    speed = 0.9 if effect == "machine" else 1.0
    for _ in pipeline("Hello.", voice="af_heart", speed=speed):
        pass


def configure_gstreamer():
    """Let the macOS plugin scanner resolve the active interpreter's dylib."""
    if sys.platform != "darwin":
        return
    libdir = sysconfig.get_config_var("LIBDIR")
    library = sysconfig.get_config_var("LDLIBRARY")
    if libdir and library and (Path(libdir) / library).is_file():
        key = "DYLD_FALLBACK_LIBRARY_PATH"
        paths = os.environ.get(key, "").split(os.pathsep)
        if libdir not in paths:
            os.environ[key] = os.pathsep.join([libdir, *filter(None, paths)])


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Reachy voice, vision and expressive speech"
    )
    parser.add_argument(
        "--brain", action="store_true", help="Open the local live MINERVA Brain in a browser"
    )
    parser.add_argument(
        "--rerun", action="store_true", help="Open the Rerun diagnostic dashboard"
    )
    parser.add_argument(
        "--llm",
        choices=(DEFAULT_LLM, NEMOTRON),
        default=DEFAULT_LLM,
        help="Ollama model for intent, conversation, motion and vision",
    )
    parser.add_argument(
        "--text", action="store_true", help="Use typed prompts instead of VAD/ASR"
    )
    parser.add_argument(
        "--no-wake-word",
        dest="require_name",
        action="store_false",
        help="Accept voice requests without saying Minerva while idle. Interruptions still require 'Hey Minerva' or a control command.",
    )
    parser.add_argument(
        "--voice-effect",
        choices=("none", "glados", "machine", "machine-classic"),
        default="none",
        help="Apply a local DSP preset to Kokoro speech (default: none)",
    )
    parser.add_argument(
        "--speech-gain-db",
        type=float,
        default=0,
        help="Boost generated speech by 0 to 12 dB with soft peak limiting (default: 0)",
    )
    parser.add_argument(
        "--no-smart-turn",
        action="store_true",
        help="Use the full silence timeout on every turn",
    )
    parser.add_argument(
        "--asr",
        choices=("qwen", "cohere"),
        default="qwen",
        help="Local ASR: Qwen3 or 4-bit Cohere Transcribe 2.0 (requires cohere.txt)",
    )
    parser.add_argument(
        "--no-streaming-asr",
        action="store_true",
        help="Transcribe once after speech ends with Qwen (always enabled for Cohere)",
    )
    parser.add_argument(
        "--no-barge-in", action="store_true", help="Pause listening during replies"
    )
    parser.add_argument(
        "--mic",
        choices=("reachy", "local"),
        default="reachy",
        help="Use Reachy's microphone or the computer's default input",
    )
    parser.add_argument(
        "--debug-asr",
        action="store_true",
        help="Print all recognized transcripts to the terminal, including ignored speech",
    )
    parser.add_argument(
        "--no-emotions",
        dest="emotions_enabled",
        action="store_false",
        help="Disable emotion selection, recorded expressions and all antenna movements. Keep head and body controls.",
    )
    parser.add_argument(
        "--no-autonomy",
        action="store_true",
        help="Disable background motion and face tracking",
    )
    parser.add_argument(
        "--no-face-tracking", action="store_true", help="Disable visual attention"
    )
    parser.add_argument("--vad-silence-seconds", type=float, default=1.5)
    parser.add_argument("--max-utterance-seconds", type=float, default=60)
    args = parser.parse_args(argv)
    if not 0 <= args.speech_gain_db <= 12:
        parser.error("--speech-gain-db must be between 0 and 12")
    if not isfinite(args.vad_silence_seconds) or args.vad_silence_seconds <= 0:
        parser.error("--vad-silence-seconds must be finite and positive")
    if (
        not isfinite(args.max_utterance_seconds)
        or args.max_utterance_seconds <= args.vad_silence_seconds
    ):
        parser.error("--max-utterance-seconds must exceed --vad-silence-seconds")
    with ExitStack() as telemetry:
        brain.launch(telemetry, args)
        return _run(args)


def _run(args):
    configure_gstreamer()
    from kokoro import KPipeline
    from ollama import Client
    from reachy_mini import ReachyMini

    messages = initial_messages(emotions_enabled=args.emotions_enabled)
    speech_queue = Queue()
    movement_queue = Queue()
    off_center = threading.Event()
    metric = Latency()

    # Initialize before starting workers so a model-load failure cannot strand a queue.
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="mps")
    if args.voice_effect == "machine":
        from .voice import machine_pitch

        # This pipeline belongs to the speech worker for the lifetime of the app.
        pipeline.model.predictor.F0_proj.register_forward_hook(machine_pitch)
    emotions = None
    if args.emotions_enabled:
        from reachy_mini.motion.recorded_move import RecordedMoves

        emotions = RecordedMoves("pollen-robotics/reachy-mini-emotions-library")
    else:
        print("Emotions and antenna movement disabled.")
    with ExitStack() as stack:
        # Bound stalled reads in warmup, intent detection and response streaming.
        # The timeout applies between chunks, not to the whole spoken answer.
        chat = stack.enter_context(Client(timeout=30)).chat
        classify = partial(classify_request, model=args.llm, chat=chat)
        listener = None
        if not args.text:
            listener = Listener(
                classify,
                metric,
                not args.no_streaming_asr,
                debug_asr=args.debug_asr,
                asr=args.asr,
                require_name=args.require_name,
            )
            stack.callback(listener.close)
            loading = listener.worker.submit(listener.warmup)
        with ThreadPoolExecutor(1, thread_name_prefix="warmup") as startup:
            startup.submit(
                optional,
                lambda: warmup(
                    pipeline, args.voice_effect, chat, model=args.llm, messages=messages
                ),
                "Ollama and voice warmup",
            )
            smart_turn = None
            if listener and not args.no_smart_turn:
                detector = optional(SmartTurn, "Smart Turn")
                if detector:
                    pool = stack.enter_context(
                        ThreadPoolExecutor(1, thread_name_prefix="endpoint")
                    )

                    def smart_turn(samples):
                        def predict(turn):
                            brain.set_turn(turn)
                            with brain.span(
                                "turn", "Check pause", "vad>turn", model="Smart Turn v3.2",
                                detail=f"{len(samples) / 16000:.2f} s of audio",
                            ) as result:
                                done = detector(samples)
                                result["output"] = "End turn" if done else "Continue listening"
                                return done

                        return pool.submit(predict, brain.turn_id())

            if listener:
                loading.result()
            mini = stack.enter_context(
                ReachyMini(connection_mode="network", media_backend="webrtc")
            )
            control = stack.enter_context(
                MotionControl(mini, antennas_enabled=args.emotions_enabled)
            )
            if listener and not args.no_barge_in:
                listener.echo = optional(lambda: Echo(mini.media), "Barge-in")
            microphone = None
            if listener and args.mic == "local":
                from .microphone import LocalMicrophone

                microphone = stack.enter_context(LocalMicrophone())
            get_frame = stack.enter_context(
                live_dashboard(
                    mini,
                    spawn=args.rerun,
                    audio=not args.text or args.rerun,
                    listener=listener,
                    microphone=microphone,
                    metrics=metric,
                    smart_turn=smart_turn,
                    on_utterance=listener.finish if listener else None,
                    listening=listener.listening if listener else None,
                    vad_silence_seconds=args.vad_silence_seconds,
                    max_utterance_seconds=args.max_utterance_seconds,
                )
            )
        body = Body(control, off_center, autonomy=not args.no_autonomy)
        power_generation = control.generation
        asleep = control.sleeping()
        wake_instruction = (
            "Say 'wake up'" if listener else "Wake Reachy from the dashboard"
        )
        if asleep:
            body.enabled = False
            LOGGER.info("Reachy is asleep. %s to begin.", wake_instruction)
        if listener:
            body.listening = listener.hearing
        if body.autonomy and not args.no_face_tracking:
            body.start_tracking(get_frame)
            stack.callback(body.stop_tracking)
        workers = [
            threading.Thread(
                target=speech_generator,
                args=(
                    speech_queue,
                    mini,
                    pipeline,
                    args.speech_gain_db,
                    args.voice_effect,
                ),
            ),
            threading.Thread(
                target=movement_generator,
                args=(movement_queue, control, emotions, off_center, body),
            ),
        ]
        for worker in workers:
            worker.start()
        previous = None
        generation = 0
        if listener:
            listener.resume()
            print(
                "Listening for 'Hey Minerva', 'go to sleep' or 'wake up'... (Ctrl+C to stop)"
                if args.require_name
                else "Listening without a wake word. Say 'Hey Minerva' to interrupt. (Ctrl+C to stop)"
            )
        brain.phase(
            "running", smart=smart_turn is not None,
            interrupt=bool(listener and listener.echo), streaming=bool(listener and listener.streaming),
        )
        try:
            while True:
                if listener:
                    try:
                        prompt, intent, mode, look, started = listener.ready.get(
                            timeout=0.1
                        )
                    except Empty:
                        continue
                    brain.set_turn(listener.ready_turn)
                    listener.pending.clear()
                    listener.ready.task_done()
                    print(f">> {prompt}")
                else:
                    try:
                        prompt = input(">> ")
                    except EOFError:
                        break
                    started = time.monotonic()
                    brain.set_turn(brain.new_turn())
                    with brain.span("intent", "Route typed request", "mic>intent") as route:
                        retry = view_retry(prompt, previous)
                        if retry:
                            prompt, intent, mode, look = retry, "chat", False, "current"
                        else:
                            intent, mode, look = classify(prompt, typed=True)
                        route["output"] = intent
                    metric("classification", started)
                brain.accept(prompt, intent, look)
                status = "complete"
                try:
                    if previous is not None:
                        previous.cancel()
                    if asleep is not False or power_generation != control.generation:
                        power_generation = control.generation
                        measured = control.sleeping()
                        if measured is not None:
                            asleep = measured
                            if asleep:
                                body.enabled = False
                    if intent in ("sleep", "wake", "stop"):
                        movement_queue.join()
                        with body.exclusive():
                            body.enabled = False
                            control.last_gaze = None
                            if intent in ("sleep", "wake"):
                                control.wait_ready()
                            if intent == "sleep" and not asleep:
                                asleep = None
                                with brain.span("motion", "Go to sleep", "intent>motion", "motion>robot"):
                                    control.goto_sleep()
                                off_center.clear()
                                asleep = True
                            elif intent == "wake":
                                if asleep is not False or control.sleeping(
                                    include_partial=True
                                ):
                                    asleep = None
                                    with brain.span("motion", "Wake up", "intent>motion", "motion>robot"):
                                        control.wake_up()
                                    off_center.clear()
                                    asleep = False
                                body.engage(None)
                        continue
                    if asleep and intent == "chat":
                        print(
                            f"Minerva is asleep. {wake_instruction} first.", flush=True
                        )
                        continue
                    if intent != "chat":
                        continue
                    generation += 1
                    previous = Response(
                        generation,
                        started,
                        metric,
                        listener.echo if listener else None,
                        emotions_enabled=args.emotions_enabled,
                    )
                    previous.view_source = look
                    previous.motion_axes = requested_axes(prompt)
                    if listener:
                        # A scan can take several seconds before speech starts.
                        # A confirmed interruption can stop the remaining views.
                        listener.start_response(previous)
                    acknowledgement = None
                    user_message = {"role": "user", "content": prompt}
                    if look == "self":
                        photo = (ASSETS / "reachyminibody.jpg").read_bytes()
                        user_message["images"] = [
                            base64.b64encode(photo).decode("ascii")
                        ]
                        user_message["content"] += (
                            "\n[Reference photo of your own body.]"
                        )
                    elif look == "current":
                        user_message = current_view_message(
                            mini, prompt, get_frame, cancel=previous.cancelled
                        )
                    elif look != "none":
                        movement_queue.join()
                        with body.exclusive():
                            user_message, acknowledgement = execute_look(
                                control,
                                prompt,
                                get_frame,
                                look,
                                off_center,
                                cancel=previous.cancelled,
                            )
                            if user_message is None and not previous.cancelled.is_set():
                                body.enabled = False
                    if previous.cancelled.is_set():
                        continue
                    if look == "current":
                        previous.view_prompt = prompt
                    if args.debug_asr:
                        LOGGER.info(
                            "Request route look=%s images=%d reasoning=%s",
                            look,
                            len((user_message or {}).get("images", [])),
                            mode,
                        )
                    previous.preserve_view = (
                        discussing_action(prompt)
                        or look
                        not in (
                            "none",
                            "self",
                            "current",
                        )
                        or (look == "current" and off_center.is_set())
                    )
                    if user_message is not None:
                        body.engage(previous)
                    try:
                        expression = None
                        if look == "none":
                            if args.emotions_enabled:
                                expression = requested_expression(prompt)
                            elif expression_request(prompt):
                                acknowledgement = "Emotion animations are disabled."
                            elif (
                                previous.motion_axes
                                and previous.motion_axes <= ANTENNA_AXES
                                and not discussing_action(prompt)
                            ):
                                acknowledgement = "Antenna movement is disabled."
                        if expression:
                            previous.direct_expression = True
                            movement_queue.put(Job(previous, expression))
                            while not previous.motion_ready.wait(0.05):
                                if previous.cancelled.is_set():
                                    break
                            acknowledgement = (
                                "Here you go."
                                if previous.motion_started
                                else "I couldn't start that movement."
                            )
                        if acknowledgement:
                            previous.queued_sentences += 1
                            previous.speech_source = "motion"
                            brain.update_turn(previous.turn_id, reply=acknowledgement)
                            speech_queue.put(Job(previous, acknowledgement))
                        else:
                            try:
                                generate_response(
                                    chat,
                                    messages,
                                    user_message,
                                    mode,
                                    previous,
                                    speech_queue,
                                    movement_queue,
                                    model=args.llm,
                                )
                            except Exception:
                                # Let complete, already queued sentences finish.
                                status = "failed"
                                LOGGER.exception("Response stream failed")
                            if (
                                not previous.queued_sentences
                                and not previous.cancelled.is_set()
                            ):
                                previous.queued_sentences += 1
                                previous.speech_source = None
                                fallback = "I couldn't get a reply. Please try again."
                                brain.update_turn(previous.turn_id, reply=fallback)
                                speech_queue.put(Job(previous, fallback))
                    except BaseException:
                        previous.cancel()
                        raise
                    finally:
                        speech_queue.put(Job(previous, None))
                        speech_queue.join()
                    if args.debug_asr:
                        LOGGER.info(
                            "Speech blocks queued=%d delivered=%d cancelled=%s",
                            previous.queued_sentences,
                            len(previous.delivered),
                            previous.cancelled.is_set(),
                        )
                    remember_reply(messages, prompt, previous.delivered)
                except ControlUnavailable:
                    status = "failed"
                    LOGGER.warning(
                        "Robot control interrupted. Repeat the command after reconnection."
                    )
                except Exception:
                    status = "failed"
                    if previous:
                        previous.cancel()
                    LOGGER.exception("Conversation turn failed")
                finally:
                    brain.update_turn(brain.turn_id(), status=status)
                    body.response = None
                    if listener:
                        listener.end_response()
        except KeyboardInterrupt:
            print("Stopping...")
        finally:
            if listener:
                listener.stop()
            body.enabled = False
            if previous:
                previous.cancel()
            speech_queue.put(None)
            movement_queue.put(None)
            for worker in workers:
                worker.join()
            print("Exiting")


if __name__ == "__main__":
    main()
