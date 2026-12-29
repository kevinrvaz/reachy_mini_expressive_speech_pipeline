"""Bounded motion primitives and the background behaviour of Reachy Mini."""

import json
import logging
import math
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from threading import Event, Lock, Thread

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import brain
from .motion_requests import PoseStep, parse_motion

LOGGER = logging.getLogger(__name__)

# Degrees except translations (mm). Head yaw is relative to the body.
AXES = ("body_yaw", "yaw", "pitch", "roll", "x", "y", "z", "right", "left")
ANTENNA_AXES = frozenset(AXES[7:])
LIMIT = np.array([45, 22, 12, 12, 8, 6, 5, 45, 45], float)
# Only the measured start may exceed translation targets. The controller
# moves back inside the command envelope before adding expressive offsets.
START_LIMIT = LIMIT + 1
START_LIMIT[0] = 70  # a held turn can reach 67 degrees
START_LIMIT[3] = 20  # recorded expressions may end with more roll
START_LIMIT[4:7] = [15, 15, 21]
SPEED = np.array([42, 40, 35, 35, 22, 20, 20, 85, 85], float)
# A 5° swing at 2.5 Hz peaks at 79°/s, within the antenna speed limit.
LISTEN_SWING = 5.0
LISTEN_HZ = 2.5
NEUTRAL = np.array([0, 0, 0, 0, 0, 0, 0, -10, 10], float)
GESTURES = {
    "nod": (2, (6, -3, 0)),
    "slow_nod": (2, (7, -2, 0)),
    "shake": (1, (6, -6, 0)),
    "tilt": (3, (8, 0)),
    "lean_in": (4, (6, 0)),
    "recoil": (4, (-6, 0)),
}
# Curiosity, confidence, energy, amusement and attention.
MOODS = {
    "calm": (0.3, 0.6, 0.3, 0.1, 0.6),
    "curious": (1, 0.55, 0.65, 0.25, 1),
    "playful": (0.6, 0.85, 0.95, 1, 0.8),
    "confident": (0.3, 1, 0.75, 0.2, 0.8),
    "uncertain": (0.7, 0.15, 0.4, 0.1, 0.85),
    "tired": (0.2, 0.4, 0.1, 0.05, 0.35),
    "attentive": (0.6, 0.7, 0.5, 0.1, 1),
}


@dataclass(frozen=True)
class Action:
    kind: str
    value: str | dict
    duration: float = 0.7

    def without_antennas(self):
        if self.kind not in ("motion", "adjust") or ANTENNA_AXES.isdisjoint(self.value):
            return self
        pose = {key: v for key, v in self.value.items() if key not in ANTENNA_AXES}
        return Action(self.kind, pose, self.duration) if pose else None

    @classmethod
    def parse(cls, kind, text):
        if len(text) > 512:
            raise ValueError("Motion tag too long")
        if kind == "gesture" and text in GESTURES:
            return cls(kind, text)
        if kind == "mood":
            # The model can borrow a recording number, e.g. "attentive1".
            # Only select a known mood, never start the corresponding recording.
            mood = re.sub(r"\d+$", "", text)
            if mood in MOODS:
                return cls(kind, mood)
        if kind not in ("motion", "adjust"):
            raise ValueError("Unknown gesture or mood")
        data = json.loads(text)
        if not isinstance(data, dict) or not data:
            raise ValueError("Expected a pose")
        pose = {}
        for key, value in data.items():
            if key in ("head", "antennas"):
                allowed = AXES[1:7] if key == "head" else AXES[7:]
                if not isinstance(value, dict) or not set(value) <= set(allowed):
                    raise ValueError("Invalid pose axes")
                pose.update(value)
            elif key in ("duration", "body_yaw", "lean"):
                pose[key] = value
            elif key != "easing" or value != "ease_in_out":
                raise ValueError("Unknown motion field")
        if any(
            type(v) not in (int, float) or not -10000 <= v <= 10000
            for v in pose.values()
        ):
            raise ValueError("Invalid motion value")
        duration = pose.pop("duration", 0.7)
        if "lean" in pose:
            pose["x"] = pose.pop("lean") * 8
        if not pose or not 0.2 <= duration <= 3:
            raise ValueError("Expected a pose lasting 0.2 to 3 seconds")
        if any(abs(value) > LIMIT[AXES.index(key)] for key, value in pose.items()):
            raise ValueError("Model pose exceeds movement limits")
        return cls(kind, pose, duration)


EXPRESSIONS = {
    "anger": "furious1",
    "angry": "furious1",
    "furious": "furious1",
    "fear": "fear1",
    "afraid": "scared1",
    "scared": "scared1",
    "happy": "cheerful1",
    "happiness": "cheerful1",
    "curious": "curious1",
    "confused": "confused1",
    "surprised": "amazed1",
    "calm": "calming1",
}


ADDRESS = re.compile(
    r"^(?:(?:hey|hi|hello)[\s,.!?-]+)?minerva(?:[\s,.!?:-]+|$)", re.IGNORECASE
)

KEEP_BASE = re.compile(
    r",? (?:without (?:moving|turning|rotating) (?:your |the )?(?:body|base)"
    r"|(?:and keep|while keeping) (?:your |the )?(?:body|base) (?:still|fixed))[.!?]*$",
    re.IGNORECASE,
)


def requested_axes(text):
    """Constrain model-generated motion when the user specifies body parts."""
    prompt, fixed = KEEP_BASE.subn("", ADDRESS.sub("", text.strip()).casefold())
    if re.search(r"\b(?:body|base)\b", prompt) and not fixed:
        return None
    head = re.search(
        r"\b(?:turn|rotate|move|point|tilt|aim|look|roll|pitch|yaw|raise|lower|lift)"
        r" (?:only |just )?(?:your |the )?head\b",
        prompt,
    )
    ears = re.findall(
        r"\b(?:move|lift|raise|lower|wiggle|wave|twitch|adjust|rotate)"
        r" (?:only |just )?(?:both (?:of )?)?(?:your |the )?(?:(left|right) )?"
        r"(?:antennae|antennas?)\b",
        prompt,
    )
    if not head and not ears and not fixed:
        return None
    axes = set(AXES[1:7]) if head or not ears else set()
    for side in ears:
        axes.update([side] if side else AXES[7:])
    return frozenset(axes)


# Match the entire question. A phrase inside a quote, a direction to inspect
# or a request to scan needs different handling from a stationary view.
CURRENT_VIEW = re.compile(
    r"(?:(?:can|could|would|will) you )?(?:please )?"
    r"(?:(?:(?:describe|tell me|show me)(?: in detail)? )?"
    r"(?:what (?:(?:do|can) you (?:see|observe)|you (?:can )?(?:see|observe))"
    r"(?: in front of you| through your camera| around you)?"
    r"|what(?:'s|’s| is) (?:in front of you|in (?:the frame|your (?:view|field of view))))"
    r"|describe (?:your (?:current view|surroundings)|the scene(?: in front of you)?)"
    r"|look at this|what am i holding)"
    r"(?: (?:right )?now| there)?(?: in (?:more |great )?detail)?(?:,? please)?[.!?]*",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def recording_kinematics():
    from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics

    # Reachy Mini MJCF yaw_body, stewart_1 ... stewart_6 joint ranges.
    limits = np.radians(
        [[-160, 160], [-48, 80], [-80, 70], [-48, 80], [-80, 48], [-70, 80], [-80, 48]]
    )
    return AnalyticalKinematics(), limits


def pose_values(head, antennas, body_yaw):
    """Convert SDK coordinates to the controller's degrees and millimeters."""
    roll, pitch, yaw = Rotation.from_matrix(head[:3, :3]).as_euler("xyz", degrees=True)
    body = math.degrees(body_yaw)
    return np.array(
        [
            body,
            (yaw - body + 180) % 360 - 180,
            pitch,
            roll,
            *head[:3, 3] * 1000,
            *np.degrees(antennas),
        ]
    )


def checked_recording(move, last_sample, name, *, loop=False):
    """Check the exact frames sent to Reachy, scaling the whole pose track uniformly."""
    from reachy_mini.utils import create_head_pose
    from reachy_mini.utils.interpolation import linear_pose_interpolation

    ik, limits = recording_kinematics()
    frames = [
        move.evaluate(min(i / 50, last_sample))
        for i in range(math.ceil(last_sample * 50) + 1)
    ]
    # A thinking loop can stop on any frame. Other recordings should finish
    # inside the measured starting range so the next pose can take over.
    # Leave tracking error margin without changing the actual feedback guard.
    endings = frames if loop else frames[-1:]
    peaks = np.max(np.abs([pose_values(*frame) for frame in endings]), axis=0)
    envelope = 0.8 * (LIMIT if loop else START_LIMIT)
    head_scale = 1 / max(1.0, np.max(peaks[1:7] / envelope[1:7]))
    ear_scale = 1 / max(1.0, np.max(peaks[7:] / envelope[7:]))
    for factor in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        scale = factor * head_scale
        checked = []
        for head, antennas, yaw in frames:
            if scale < 1:
                origin = create_head_pose(yaw=yaw, degrees=False)
                head = linear_pose_interpolation(origin, head, scale)
            if ear_scale < 1:
                antennas = np.asarray(antennas) * ear_scale
            joints = ik.ik(head, yaw)
            if not np.all((joints >= limits[:, 0]) & (joints <= limits[:, 1])):
                break
            checked.append((head, antennas, yaw))
        else:
            if scale < 1 or ear_scale < 1:
                LOGGER.info(
                    "Using %.0f%% head and %.0f%% antenna motion for %s to fit pose limits",
                    scale * 100,
                    ear_scale * 100,
                    name,
                )
            return checked
    raise ValueError(f"No reachable trajectory for {name}")


def expression_request(text):
    """Identify an explicit request without selecting a recording."""
    match = re.fullmatch(
        r"(?:please )?(?:try )?(?:show(?: me)?|simulate|simulating|act|express|play|do)"
        r" (?:an? |the )?(?P<name>\w+)(?: emotion| expression| animation| gesture)?[.!?]*",
        ADDRESS.sub("", text.strip()),
        re.IGNORECASE,
    )
    if match:
        name = match["name"].lower()
        if name in EXPRESSIONS:
            return name


def requested_expression(text):
    return EXPRESSIONS.get(expression_request(text))


def direct_request(text, *, allow_bare=False):
    """Recognize only complete commands, with limited in-session follow-ups."""
    prompt = ADDRESS.sub("", text.strip())
    if not allow_bare and prompt == text.strip():
        return None
    if CURRENT_VIEW.fullmatch(prompt):
        return "current"
    if expression_request(prompt):
        return "none"
    # A visual follow-up to a head turn needs an image at that angle.
    observation = re.fullmatch(
        r"(.+?)(?:,? and |,? then )(?:describe (?:it|what you see)|tell me what you see)[.!?]*",
        prompt,
        re.IGNORECASE,
    )
    if observation and requested_axes(observation[1]):
        direction = direct_turn(observation[1], typed=True)
        if direction and (direction.startswith("head_") or direction in ("up", "down")):
            return direction
    precise, fixed = KEEP_BASE.subn("", prompt)
    motion = parse_motion(precise)
    if motion and (
        not fixed or (isinstance(motion, PoseStep) and "body_yaw" not in motion.changes)
    ):
        return motion
    return direct_turn(prompt, typed=True)


def direct_turn(text, *, typed=False):
    """Parse a complete direction command. Only typed or in-session turns may omit the name."""
    prompt, addressed = ADDRESS.subn("", text.strip(), count=1)
    if not typed and not addressed:
        return None
    prompt, fixed = KEEP_BASE.subn("", prompt)
    if fixed and re.search(r"\b(?:body|base)\b", prompt, re.IGNORECASE):
        return None
    # Verbatim ASR retains restarts such as "fur- further". Only collapse
    # a repeated prefix of a distance modifier, never an arbitrary word.
    prompt = re.sub(
        r"\b([a-z]{2,6})[-–—]\s*(further|farther|more)\b",
        lambda m: m[2] if m[2].lower().startswith(m[1].lower()) else m[0],
        prompt,
        flags=re.IGNORECASE,
    )
    center = re.fullmatch(
        r"(?:please )?(?:center|centre|recenter)(?: (?:your |the )?(head|body))?[.!?]*",
        prompt,
        re.IGNORECASE,
    )
    if center:
        return (
            "head_center" if fixed or (center[1] or "").lower() == "head" else "center"
        )
    if re.fullmatch(
        r"(?:please )?(?:turn|rotate|look)(?: your head)? (?:behind(?: you| yourself)?|backwards?)[.!?]*",
        prompt,
        re.IGNORECASE,
    ):
        return "behind"
    prompt = re.sub(
        r"\beven (?=further\b|farther\b|more\b)", "", prompt, flags=re.IGNORECASE
    )
    # Cohere sometimes joins the words in a standalone "look up".
    prompt = re.sub(
        r"^((?:please )?)lookup(?=[.!?]*$)", r"\1look up", prompt, flags=re.IGNORECASE
    )
    if re.fullmatch(
        r"(?:(?:look|turn|move) (?:further|farther|more)|further|farther)[.!?]*",
        prompt,
        re.IGNORECASE,
    ):
        return "ask_direction" if fixed else "continue_turn"
    if re.fullmatch(
        r"(?:please )?(?:turn|rotate|move) (?:your |the )?(head|body)[.!?]*",
        prompt,
        re.IGNORECASE,
    ):
        return "ask_direction"
    if re.match(r"^(?:more|further|farther)\s", prompt, re.IGNORECASE):
        prompt = "look " + prompt
    match = re.fullmatch(
        r"(?:(?:please|can you|could you|would you)\s+)?(?:look|turn|face|move|rotate|point)\s+"
        r"(?:(?:just |only )?(?:your |the )?(head|body)\s+)?"
        r"(?:(?:a (?:little|bit) )?(more|further|farther)\s+)?"
        r"(?:(?:to|towards?)\s+)?(?:(?:your|the)\s+)?"
        r"(right|left|up|down|center|forward|straight ahead|higher|lower)"
        r"(?: (more|further|farther))?(?:,? please)?[.!?]*",
        prompt,
        re.IGNORECASE,
    )
    if not match:
        return None
    part, modifier, direction, suffix = match.groups()
    part = "head" if fixed else (part or "").lower()
    direction = direction.lower()
    relative = bool(modifier or suffix)
    if direction in ("higher", "lower"):
        relative = True
        direction = "up" if direction == "higher" else "down"
    if direction in ("center", "forward", "straight ahead"):
        if relative:
            return None
        direction = "center"
    if direction in ("up", "down"):
        if part == "body":
            return None
        part = ""
    prefix = (
        "head_" if part == "head" else "body_" if part == "body" and relative else ""
    )
    return prefix + ("more_" if relative else "") + direction


class GazeUnconfirmed(RuntimeError):
    """The task completed without matching pose feedback."""


def gaze_angles(pose):
    head, joints, _ = pose
    if (
        not np.isfinite(head).all()
        or not math.isfinite(joints[0])
        or head[2, 3] < -0.035
    ):
        raise GazeUnconfirmed("Invalid or sleeping starting pose")
    _, pitch, yaw = Rotation.from_matrix(head[:3, :3]).as_euler("xyz", degrees=True)
    return np.array([math.degrees(joints[0]), yaw, pitch])


def verify_gaze(control, goal, tolerance, timeout=0.75, *, start=None):
    goal = np.asarray(goal)
    deadline = time.monotonic() + timeout
    while True:
        actual = gaze_angles(control.get_pose())
        if np.all(np.abs(actual - goal) <= tolerance):
            LOGGER.info("Confirmed body, heading, pitch (degrees): %s", actual.round(1))
            return
        if time.monotonic() >= deadline:
            # Only credit an undershooting relative turn when both encoders
            # show meaningful progress in the requested direction.
            if start is not None:
                travel = goal[:2] - start[:2]
                moved = (actual[:2] - start[:2]) * np.sign(travel)
                if (
                    np.all(np.sign(travel) == np.sign(travel[0]))
                    and np.all(moved >= np.maximum(1.0, 0.30 * np.abs(travel)))
                    and np.all(moved <= np.abs(travel) + tolerance[:2])
                    and np.all(np.abs(actual - goal) <= [8, 8, tolerance[2]])
                ):
                    LOGGER.info(
                        "Partial turn from %s to %s, target %s",
                        start.round(1),
                        actual.round(1),
                        goal.round(1),
                    )
                    return
            raise GazeUnconfirmed(
                f"Requested body, heading, pitch {goal.round(1)}, measured {actual.round(1)}"
            )
        time.sleep(0.05)


def adjust_gaze(control, direction):
    """Compute in world coordinates, keeping head-only turns relative to the base."""
    from reachy_mini.utils import create_head_pose

    pose = control.get_pose()
    start = gaze_angles(pose)
    body, yaw, pitch = start
    maximum = 67.0  # Same total range as 45 degrees body + 22 degrees neck.
    if abs(body) > maximum + 3 or abs(yaw - body) > LIMIT[1] + 3:
        raise GazeUnconfirmed("Current heading outside adjustment range")
    head_only = direction.startswith("head_")
    direction = direction.removeprefix("head_")
    relative = direction.startswith("more_")
    axis = direction.removeprefix("more_")
    tolerance = np.array([5.0, 5.0, 4.0])
    if head_only and axis in ("left", "right", "center"):
        sign = {"left": 1, "right": -1, "center": 0}[axis]
        offset = yaw - body + sign * 8 if relative else sign * 14
        yaw = body + np.clip(offset, -LIMIT[1], LIMIT[1])
        if relative and (yaw - start[1]) * sign < 1:
            return False
        pitch = np.clip(pitch, -LIMIT[2], LIMIT[2])
        tolerance[0] = 2.0
        tolerance[1] = min(3.0, max(0.5, abs(yaw - start[1]) * 0.5))
    elif axis in ("up", "down"):
        yaw = body + np.clip(yaw - body, -LIMIT[1], LIMIT[1])
        sign = -1 if axis == "up" else 1
        pitch = np.clip(pitch + sign * 4, -LIMIT[2], LIMIT[2]) if relative else sign * 9
        if relative and (pitch - start[2]) * sign < 1:
            return False
        tolerance[2] = min(3.0, max(0.5, abs(pitch - start[2]) * 0.5))
    elif relative and axis in ("left", "right"):
        sign = 1 if axis == "left" else -1
        yaw = np.clip(body + sign * 12, -maximum, maximum)
        if (yaw - start[0]) * sign < 1:
            return False
        body = yaw
        pitch = np.clip(pitch, -LIMIT[2], LIMIT[2])
        tolerance[0:2] = min(4.0, abs(body - start[0]) * 0.5)
    else:
        raise ValueError("Unknown direction")
    goal = np.array([body, yaw, pitch])
    # A change of gaze should not undo a deliberate lean or translation.
    translation = np.clip(pose[0][:3, 3] * 1000, -LIMIT[4:7], LIMIT[4:7])
    roll = Rotation.from_matrix(pose[0][:3, :3]).as_euler("xyz", degrees=True)[0]
    if abs(roll) > LIMIT[3]:
        roll = 0
    control.goto_target(
        head=create_head_pose(*translation, mm=True, yaw=yaw, pitch=pitch, roll=roll),
        body_yaw=math.radians(body),
        duration=max(1.2, abs(body - start[0]) / 30),
    )
    verify_gaze(
        control,
        goal,
        tolerance,
        start=start
        if relative and not head_only and axis in ("left", "right")
        else None,
    )
    return True


def sdk_target(pose):
    from reachy_mini.utils import create_head_pose

    body, yaw, pitch, roll, x, y, z, right, left = pose
    return {
        "head": create_head_pose(
            x=x, y=y, z=z, mm=True, roll=roll, pitch=pitch, yaw=body + yaw
        ),
        "antennas": [math.radians(right), math.radians(left)],
        "body_yaw": math.radians(body),
    }


def read_pose(control, *, report=True, antennas_only=False):
    head, joints, antennas = control.get_pose()
    pose = pose_values(head, antennas, joints[0])
    if not getattr(control, "antennas_enabled", True):
        # Parked antennas can remain folded after waking. Exclude these axes
        # from motion planning and keep the head and body limits in force.
        pose[7:] = NEUTRAL[7:]
    outside = np.abs(pose) > START_LIMIT
    if antennas_only:
        # No head or base targets will be sent. Keep the sleep-height guard.
        outside[:6] = False
    invalid = ~np.isfinite(pose) | outside
    if invalid.any():
        if report:
            LOGGER.warning(
                "Procedural motion paused outside working range (degrees or mm): %s",
                ", ".join(
                    f"{AXES[i]}={pose[i]:.1f} (limit ±{START_LIMIT[i]:g})"
                    for i in np.flatnonzero(invalid)
                ),
            )
        return None
    return pose


def apply_step(control, step, held, *, cancel=None):
    """Perform a relative pose from encoder feedback, then verify the changed axes."""
    note = ""
    if not getattr(control, "antennas_enabled", True) and ANTENNA_AXES.intersection(
        step.changes
    ):
        step = PoseStep(
            {k: v for k, v in step.changes.items() if k not in ANTENNA_AXES}
        )
        if not step.changes:
            return "Antenna movement is disabled."
        note = " Antenna movement is disabled."
    antennas_only = set(step.changes) <= ANTENNA_AXES
    start = read_pose(control, antennas_only=antennas_only)
    if start is None:
        raise GazeUnconfirmed("No usable starting pose")
    goal = np.clip(start, -LIMIT, LIMIT)
    goal[0] = start[0]
    if antennas_only:
        goal[:7] = start[:7]
    for key, amount in step.changes.items():
        i = AXES.index(key)
        limit = 67 if key == "body_yaw" else LIMIT[i]
        goal[i] = np.clip(start[i] + amount, -limit, limit)
        threshold = 0.5 if key in ("x", "y", "z") else 1.0
        if (goal[i] - start[i]) * np.sign(amount) < min(threshold, abs(amount) * 0.5):
            return "That's as far as I can move in that direction."
    duration = max(0.65, 1.5 * np.max(np.abs(goal - start) / SPEED))
    if antennas_only:
        # GotoMove re-solves head IK even with head=None. Stream only the
        # antenna joints so holding a high pitch cannot cause head drift.
        control.last_gaze = None
        for pose in trajectory(start, goal, duration, antennas_only=True):
            if cancel is not None and cancel.is_set():
                return None
            control.set_target(antennas=np.radians(pose[7:]).tolist())
            time.sleep(0.02)
    else:
        ik, limits = recording_kinematics()
        for t in np.linspace(0, 1, math.ceil(duration * 50) + 1):
            frame = sdk_target(start + (goal - start) * t)
            joints = ik.ik(frame["head"], frame["body_yaw"])
            if not np.all((joints >= limits[:, 0]) & (joints <= limits[:, 1])):
                raise GazeUnconfirmed("Pose path outside joint limits")
        if cancel is not None and cancel.is_set():
            return None
        control.last_gaze = None
        control.goto_target(**sdk_target(goal), duration=float(duration))
    held.set()
    deadline = time.monotonic() + 0.75
    axes = [AXES.index(k) for k in step.changes]
    tolerance = np.minimum(np.abs(goal - start) * 0.65, [4, 4, 3, 3, 2, 2, 2, 5, 5])
    while True:
        if cancel is not None and cancel.is_set():
            return None
        actual = read_pose(control, report=False, antennas_only=antennas_only)
        if actual is not None and np.all(
            np.abs(actual - goal)[axes] <= tolerance[axes]
        ):
            control.last_gaze = step.continuation()
            LOGGER.info("Confirmed pose %s", actual.round(2))
            if any(
                abs(goal[AXES.index(k)] - start[AXES.index(k)] - v) > 0.01
                for k, v in step.changes.items()
            ):
                return "I've moved as far as I can." + note
            return "I've finished moving." + note
        if time.monotonic() >= deadline:
            if actual is not None and set(step.changes) <= {"x", "y", "z"}:
                travel = goal[axes] - start[axes]
                moved = (actual[axes] - start[axes]) * np.sign(travel)
                if np.all(moved >= np.maximum(1.0, 0.35 * np.abs(travel))) and np.all(
                    moved <= np.abs(travel)
                ):
                    LOGGER.info(
                        "Partial translation (mm) %s of %s",
                        moved.round(2),
                        np.abs(travel).round(2),
                    )
                    control.last_gaze = step.continuation()
                    return "I moved partway." + note
            raise GazeUnconfirmed(f"Pose goal {goal}, measured {actual}")
        time.sleep(0.05)


def trajectory(
    start, target, duration, *, hold_base=False, relative=False, antennas_only=False
):
    """Smoothstep with a bounded peak rate, even after a scheduler stall."""
    yaw = target[0]
    target = np.clip(target, -LIMIT, LIMIT)
    if relative:
        target[0] = np.clip(yaw, -67, 67)
    if hold_base:
        target[0] = start[0]
    if antennas_only:
        target[:7] = start[:7]
    duration = max(duration, 1.5 * np.max(np.abs(target - start) / SPEED))
    steps = max(1, math.ceil(duration * 50))
    for i in range(1, steps + 1):
        u = i / steps
        yield start + (target - start) * (u * u * (3 - 2 * u))


class Attention:
    """One local face direction and a short-lived scene change. Never save frames."""

    def __init__(self):
        self.face = None
        self.change = None
        self.previous = None
        self.last_frame = 0.0
        self.stop = Event()

    def observe(self, frame, detector, now):
        small = cv2.resize(frame, (320, 192), interpolation=cv2.INTER_AREA)
        faces = None
        if detector is not None:
            with brain.span(
                "yunet", "Find faces", "camera>yunet", model="YuNet",
                detail="320 × 192 BGR", background=True, turn=0,
            ) as call:
                faces = detector.detect(small)[1]
                count = len(faces) if faces is not None else 0
                call["output"] = f"{count} face" if count == 1 else f"{count} faces"
                if count:
                    call["links"] = ("camera>yunet", "yunet>autonomy")
        if faces is not None and len(faces):
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4]
            self.face = (now, float(1 - (x + w / 2) / 160), float((y + h / 2) / 96 - 1))
        gray = cv2.resize(
            cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
            (16, 10),
            interpolation=cv2.INTER_AREA,
        )
        if self.previous is not None:
            _rows, cols = np.where(cv2.absdiff(gray, self.previous) > 40)
            if 5 <= len(cols) <= 36:
                self.change = (now, float(1 - cols.mean() / 7.5))
        self.previous = gray
        self.last_frame = now

    def watch(self, get_frame, enabled):
        while not enabled():
            if self.stop.wait(0.25):
                return
        try:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                "opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx"
            )
            detector = cv2.FaceDetectorYN.create(path, "", (320, 192), 0.85)
        except (ImportError, OSError, RuntimeError, cv2.error, ValueError) as error:
            detector = None
            brain.configure(tracking=False)
            LOGGER.warning(
                "Face tracking unavailable, using scene changes only: %s", error
            )
        while not self.stop.wait(0.25):
            if not enabled():
                self.previous = None
                continue
            try:
                frame = get_frame(after=self.last_frame)
                if frame is not None:
                    self.observe(frame, detector, time.monotonic())
            except (RuntimeError, cv2.error, ValueError):
                LOGGER.exception("Visual attention paused")
                self.stop.wait(2)


class Body:
    """Idle ticks and gestures share one movement worker. Scans and power take priority."""

    def __init__(self, control, held, *, autonomy=True):
        self.control = control
        self.antennas_enabled = getattr(control, "antennas_enabled", True)
        self.held = held
        self.autonomy = autonomy
        self.lock = Lock()
        self.attention = Attention()
        # Before the first accepted turn, only the listening indicator can move.
        self.enabled = True
        self.engaged = False
        self.listening = Event()
        self.antennas_only = False
        self.response = None
        self.pose = None
        self.rest = None
        self.mood = np.array(MOODS["calm"])
        self.last_tick = 0.0
        self.retry_at = 0.0
        self.last_face = 0.0
        self.search_until = 0.0
        self.next_glance = 0.0
        self.last_connection = None
        self.pose_warning = False
        self.glance = (0.0, 0.0)

    def start_tracking(self, get_frame):
        worker = Thread(
            target=self.attention.watch,
            args=(get_frame, self.tracking_enabled),
            daemon=True,
            name="face-tracking",
        )
        worker.start()
        self.tracker = worker

    def tracking_enabled(self):
        return (
            self.enabled
            and self.engaged
            and not self.held.is_set()
            and not self.lock.locked()
        )

    def stop_tracking(self):
        self.attention.stop.set()
        self.tracker.join(timeout=1)

    @contextmanager
    def exclusive(self):
        with self.lock:
            self.pose = self.rest = None
            self.search_until = 0.0
            self.attention.last_frame = 0.0
            self.attention.face = self.attention.change = None
            yield

    def engage(self, response):
        self.response = response
        self.enabled = True
        self.engaged = True
        if (
            self.attention.last_frame
            and time.monotonic() - self.attention.last_frame < 1
        ):
            self.search_until = time.monotonic() + 2.5

    def sense(self, name):
        name = re.sub(r"\d+$", "", name)
        mood = {
            "happy": "playful",
            "cheerful": "playful",
            "laughing": "playful",
            "amazed": "curious",
            "confused": "uncertain",
            "thoughtful": "curious",
            "understanding": "attentive",
            "exhausted": "tired",
        }.get(name, name)
        if mood in MOODS:
            self.mood += 0.55 * (np.array(MOODS[mood]) - self.mood)

    def sync(self, *, antennas_only=False):
        # Recheck the full pose before using it to move the head or body.
        generation = self.control.generation
        if self.last_connection != generation or self.antennas_only != antennas_only:
            self.pose = None
            self.last_connection = generation
            self.antennas_only = antennas_only
        if self.pose is None:
            self.pose = read_pose(
                self.control, report=not self.pose_warning, antennas_only=antennas_only
            )
            self.pose_warning = self.pose is None
            if self.pose is None:
                self.retry_at = time.monotonic() + 1
                return False
            self.rest = np.clip(self.pose, -LIMIT, LIMIT)
        return True

    def perform(self, action, cancel):
        if cancel.is_set():
            return
        if action.kind == "mood":
            if self.antennas_enabled:
                self.sense(action.value)
            return
        if not self.antennas_enabled:
            action = action.without_antennas()
            if action is None:
                return
        antennas_only = (
            action.kind in ("motion", "adjust") and set(action.value) <= ANTENNA_AXES
        )
        if antennas_only:
            # Discard any in-flight indicator targets. Start from the encoders.
            self.pose = None
        if not self.sync(antennas_only=antennas_only):
            return
        base = np.clip(self.pose, -LIMIT, LIMIT)
        if antennas_only:
            base[:7] = self.pose[:7]
        hold_base = (
            action.kind not in ("motion", "adjust") or "body_yaw" not in action.value
        )
        # A relative motion starts from the held angle, which may already
        # exceed the model's absolute yaw limit after a "further" request.
        if hold_base or action.kind == "adjust":
            base[0] = self.pose[0]
        if action.kind in ("motion", "adjust"):
            target = base.copy()
            for axis, value in action.value.items():
                i = AXES.index(axis)
                target[i] = value + (base[i] if action.kind == "adjust" else 0)
            targets = [(target, action.duration)]
        else:
            axis, amounts = GESTURES[action.value]
            targets = []
            for amount in amounts:
                target = base.copy()
                target[axis] += amount * (0.65 + 0.45 * self.mood[2])
                duration = 0.5 if action.value == "slow_nod" else 0.28
                targets.append((target, duration * (1.2 - 0.45 * self.mood[2])))
        if action.kind in ("motion", "adjust"):
            self.control.last_gaze = None
        if np.any(base != self.pose):
            targets.insert(0, (base, 0.8))
        for target, duration in targets:
            for pose in trajectory(
                self.pose,
                target,
                duration,
                hold_base=hold_base,
                relative=action.kind == "adjust",
                antennas_only=antennas_only,
            ):
                if cancel.is_set():
                    return
                if antennas_only:
                    self.control.set_target(antennas=np.radians(pose[7:]).tolist())
                else:
                    self.control.set_target(**sdk_target(pose))
                self.pose = pose
                self.rest = pose.copy()
                if cancel.wait(0.02):
                    return
        if action.kind in ("motion", "adjust"):
            delta = {
                key: self.pose[AXES.index(key)] - base[AXES.index(key)]
                for key in action.value
            }
            delta = {k: v for k, v in delta.items() if abs(v) > 0.01}
            self.control.last_gaze = PoseStep(delta).continuation() if delta else None
            if antennas_only:
                # The next indicator or full-body move needs a new measurement.
                self.last_connection = None
            if np.max(np.abs(self.pose - NEUTRAL)) > 0.5:
                self.held.set()
            else:
                self.held.clear()

    def tick(self, now):
        if not self.autonomy or not self.enabled or now < self.retry_at:
            return
        response = self.response
        # The conversation thread may end the response during this tick.
        # Take the level from the same response that reported playback.
        level = (
            response.speech_level
            if response is not None
            and response.playing
            and not response.cancelled.is_set()
            else None
        )
        listening = self.listening.is_set() and level is None
        antennas_only = (
            not self.engaged
            or self.held.is_set()
            or (
                response is not None
                and (response.motion_axes is not None or response.preserve_view)
            )
        )
        if antennas_only and not self.antennas_enabled:
            return
        # Only finish a swing that we started on this connection.
        if (
            antennas_only
            and not listening
            and (
                not self.antennas_only
                or self.pose is None
                or self.last_connection != self.control.generation
            )
        ):
            return
        if not self.control.available():
            self.pose = None
            return
        if not self.sync(antennas_only=antennas_only):
            return
        dt = min(0.05, max(0.0, now - self.last_tick))
        self.last_tick = now
        outside = np.any(np.abs(self.pose) > LIMIT)
        if antennas_only or outside:
            target = self.rest.copy()
        else:
            target = self._idle_target(now, dt, listening, level)
        max_step = SPEED * dt * 0.45
        if listening and self.antennas_enabled:
            swing = LISTEN_SWING * math.sin(math.tau * LISTEN_HZ * now)
            target[7:] = self.rest[7:] + [-swing, swing]
        if listening or antennas_only:
            max_step[7:] = SPEED[7:] * dt
        step = np.clip(np.clip(target, -LIMIT, LIMIT) - self.pose, -max_step, max_step)
        if antennas_only:
            if np.any(step[7:]):
                ears = self.pose[7:] + step[7:]
                self.control.set_target(antennas=np.radians(ears).tolist())
                self.pose[7:] = ears
                self._report_target(response, listening, level)
            if not listening and np.allclose(self.pose[7:], self.rest[7:]):
                self.pose = None
            return
        if outside or np.max(np.abs(step)) > 0.10:
            pose = self.pose + step
            self.control.set_target(**sdk_target(pose))
            self.pose = pose
            self._report_target(response, listening, level)

    @staticmethod
    def _report_target(response, listening, level):
        if not brain.enabled():
            return
        links = ["autonomy>motion", "motion>robot"]
        if listening:
            links.append("vad>autonomy")
        if level is not None:
            links.append("speaker>autonomy")
        brain.mark(
            "autonomy", "Update idle pose", *links,
            background=True, turn=response.turn_id if response else 0,
            output="Listening" if listening else "Speech" if level is not None else "Autonomy",
        )

    def _idle_target(self, now, dt, listening, level):
        self.mood += (np.array(MOODS["calm"]) - self.mood) * dt / 45
        curiosity, confidence, energy, amusement, attention = self.mood
        face = self.attention.face
        if face and now - face[0] < 0.65 and face[0] > self.last_face:
            self.last_face = face[0]
            _, dx, dy = face
            if abs(dx) > 0.12:
                yaw = np.clip(self.pose[0] + self.pose[1] + dx * 12, -35, 35)
                self.rest[0:2] = [yaw * 0.6, yaw * 0.4]
            if abs(dy) > 0.14:
                self.rest[2] = np.clip(self.pose[2] + dy * 5, -8, 8)
        target = self.rest.copy()
        if not face or now - face[0] > 3:
            if now < self.search_until:
                target[1] += 6 * math.sin((self.search_until - now) * 2.5)
            elif not listening and level is None:
                change = self.attention.change
                if change and now - change[0] < 0.6 and now > self.next_glance:
                    self.glance = (now, change[1] * 7)
                    self.next_glance = now + 6
                elapsed = now - self.glance[0]
                if 0 < elapsed < 2:
                    target[1] += self.glance[1] * math.sin(elapsed * math.pi / 2)
        target[6] += 0.7 * math.sin(now * 1.5)
        target[3] += curiosity * 1.8 * math.sin(now * 0.74)
        target[4] += (1 + attention * 3) if listening else confidence - 0.5
        if level is not None:
            target[2] += level * (2 + energy * 2)
        if self.antennas_enabled:
            flick = (1 + energy * 2) * math.sin(now * 1.9)
            if level is not None:
                flick += level * 6
            target[7:9] += [-flick, flick + amusement * 3]
        return target
