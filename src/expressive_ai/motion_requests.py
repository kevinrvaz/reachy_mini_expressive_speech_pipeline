"""Local, whole-utterance motion requests. Distances are mm and angles are degrees."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PoseStep:
    changes: dict[str, float]

    def continuation(self):
        # Keep the direction of a combined motion and avoid repeating a large turn.
        factor = max(1.0, *(abs(v) / STEP[k] for k, v in self.changes.items()))
        return PoseStep({key: value / factor for key, value in self.changes.items()})


STEP = {
    "body_yaw": 12,
    "yaw": 8,
    "pitch": 4,
    "roll": 5,
    "x": 4,
    "y": 3,
    "z": 2.5,
    "left": 15,
    "right": 15,
}
# Reachy's positive roll tips the top of the head to its right.
DIRECTIONS = {
    "x": ("forward", "back"),
    "y": ("left", "right"),
    "z": ("up", "down"),
    "roll": ("right", "left"),
    "pitch": ("down", "up"),
    "yaw": ("left", "right"),
    "body_yaw": ("left", "right"),
}


def parse_motion(prompt):
    text = re.sub(r"\s+", " ", prompt.lower().strip().rstrip(".!?"))
    text = re.sub(r"^(?:(?:can|could|would) you )?(?:please )?", "", text)
    text = re.sub(r",? please$", "", text)
    if re.fullmatch(
        r"(?:scan(?: around)?(?: (?:the |your |our |my )?(?:room|surroundings|area|environment))?"
        r"|look around|survey (?:the room|your surroundings))"
        r"(?: and (?:tell me|describe) what you see)?",
        text,
    ):
        return "around"
    tilt = re.fullmatch(
        r"give your head a (?:small |gentle |slight )?tilt (?:to the )?(left|right)",
        text,
    )
    if tilt:
        return PoseStep({"roll": -5 if tilt[1] == "left" else 5})
    small_turn = re.fullmatch(
        r"(?:turn|rotate|move|point) (?:only |just )?(?:your |the )?head "
        r"(?:a little|slightly|a bit) (?:to |towards? )?(?:the |your )?(left|right|up|down)",
        text,
    )
    if small_turn:
        direction = small_turn[1]
        if direction in ("up", "down"):
            return PoseStep({"pitch": -4 if direction == "up" else 4})
        return PoseStep({"yaw": 7 if direction == "left" else -7})
    diagonal = re.fullmatch(
        r"(?:turn|rotate|move|point) (?:only |just )?(?:your |the )?head "
        r"(?:(?:to|towards?) (?:the |your )?)?(left|right) and (?:look |tilt )?(up|down)",
        text,
    )
    if diagonal:
        return PoseStep(
            {
                "yaw": 14 if diagonal[1] == "left" else -14,
                "pitch": -9 if diagonal[2] == "up" else 9,
            }
        )
    antenna = re.fullmatch(
        r"(?:move|lift|raise|lower) (?:both (?:of )?)?(?:your |the )?(antennas|antennae)(?: (up|down))?",
        text,
    )
    if antenna:
        if (
            text.startswith(("lift ", "raise "))
            and antenna[2] == "down"
            or text.startswith("lower ")
            and antenna[2] == "up"
        ):
            return None
        delta = -15 if text.startswith("lower ") or antenna[2] == "down" else 15
        return PoseStep({"left": delta, "right": -delta})
    # Recognize a precise pose as a single command. Reject the whole command
    # when any clause is unknown, negated, or uses the wrong unit.
    changes = {}
    for clause in text.split(" and "):
        numeric = re.fullmatch(
            r"(?:(translate|rotate) (?:your head )?(?:(?:along|around|about) (?:the )?)?)?"
            r"(x|y|z|head yaw|body yaw|pitch|roll|yaw)(?:[- ]axis)? (?:by )?"
            r"([+-]?\d{1,3}(?:\.\d+)?) ?(mm|millimeters?|millimetres?|degrees?|°)",
            clause,
        )
        if numeric:
            verb, axis, amount, unit = numeric.groups()
            if axis in ("x", "y", "z"):
                if verb == "rotate":
                    axis = {"x": "roll", "y": "pitch", "z": "yaw"}[axis]
                elif verb != "translate":
                    return None
            elif verb == "translate":
                return None
            axis = {"head yaw": "yaw", "body yaw": "body_yaw"}.get(axis, axis)
            if axis in changes or unit.startswith("m") != (axis in ("x", "y", "z")):
                return None
            changes[axis] = float(amount)
            continue
        match = re.fullmatch(
            r"(lean|shift|slide|translate|move|tilt|roll|pitch|yaw|rotate|turn|raise|lower|lift)"
            r"(?: (?:your |the )?(head|body|left antenna|right antenna|antennae|antennas))?"
            r"(?: (?:by )?(\d{1,3}(?:\.\d+)?) ?(mm|millimeters?|millimetres?|degrees?|°))?"
            r"(?: (?:to (?:the |your )?)?(forward|forwards|back|backward|backwards|up|down|left|right))?"
            r"(?: (?:by )?(\d{1,3}(?:\.\d+)?) ?(mm|millimeters?|millimetres?|degrees?|°))?",
            clause,
        )
        if not match:
            return None
        verb, part, before, unit1, direction, after, unit2 = match.groups()
        if before and after:
            return None
        amount, unit = before or after, unit1 or unit2
        if part and "antenna" in part:
            if (
                verb not in ("raise", "lower", "lift")
                or direction
                or (unit and unit.startswith("m"))
            ):
                return None
            sides = (
                ("left", "right")
                if part in ("antennas", "antennae")
                else (part.split()[0],)
            )
            for side in sides:
                if side in changes:
                    return None
                sign = 1 if side == "left" else -1
                changes[side] = (
                    sign * (-1 if verb == "lower" else 1) * float(amount or STEP[side])
                )
            continue
        if part == "body" and verb not in ("rotate", "turn", "yaw"):
            return None
        if verb in ("raise", "lower", "lift"):
            if part != "head" or direction:
                return None
            axis, direction = "z", "down" if verb == "lower" else "up"
        elif verb in ("lean", "shift", "slide", "translate", "move"):
            if (
                verb == "move"
                and not amount
                and direction in ("left", "right", "up", "down")
            ):
                return None  # existing directional gaze commands
            if direction in ("backward", "backwards"):
                direction = "back"
            elif direction == "forwards":
                direction = "forward"
            axis = {"left": "y", "right": "y", "up": "z", "down": "z"}.get(
                direction, "x"
            )
        elif verb in ("roll", "tilt", "pitch"):
            axis = (
                "pitch"
                if verb == "pitch" or (verb == "tilt" and direction in ("up", "down"))
                else "roll"
            )
        else:
            if not amount and verb != "yaw":
                return None
            axis = "body_yaw" if part == "body" else "yaw"
        if axis in changes or direction not in DIRECTIONS[axis]:
            return None
        if unit and unit.startswith("m") != (axis in ("x", "y", "z")):
            return None
        sign = 1 if direction == DIRECTIONS[axis][0] else -1
        changes[axis] = sign * float(amount or STEP[axis])
    return PoseStep(changes) if changes and all(changes.values()) else None
