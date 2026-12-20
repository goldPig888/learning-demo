"""PEAR's conversation protocol for LIBERO, reproduced from PEAR's own code so the checkpoint sees what it was
trained on:

* system prompt: ``pear/envs/system_prompt.md`` with the LIBERO ENVIRONMENT section and the task,
* each user turn: the robot's quantities as JSON, a reminder, then ``[agentview]`` and ``[wrist]`` frames,
* each answer: reasoning, then exactly one fenced json block with a change for every quantity.

Two things are added for this demo, both only to the first user turn and both off by default:
model-picked key frames (sent once, before the live frames, as PEAR's robot station sends a task's reference
images) and lessons written after earlier failed attempts.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SYSTEM_TEMPLATE = (HERE / "pear_system_prompt.md").read_text()
ENVIRONMENT = (HERE / "pear_libero_environment.md").read_text().strip()
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."
CAMERAS = ("agentview", "wrist")
# what an action sets, per part (pear/envs/libero/controller.py MotionController.SCHEMA)
SCHEMA: dict[str, tuple[str, ...]] = {"arm": ("x", "y", "z", "roll", "pitch", "yaw"), "gripper": ("width",)}
JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
# PEAR shows LIBERO's frames rotated 180 degrees, so it swaps left and right in the instruction to match
MIRRORED = {"left": "right", "right": "left"}


def mirror_instruction(instruction: str) -> str:
    """The task as PEAR reads it: left and right swapped, because its frames are rotated 180 degrees."""
    return re.sub(r"\b(left|right)\b", lambda m: MIRRORED[m.group(1)], instruction)


def system_prompt(instruction: str) -> str:
    """PEAR's system prompt for one LIBERO task (JsonBlockProtocol.system_prompt)."""
    section = f"## ENVIRONMENT\n\n{ENVIRONMENT}\n\n" if ENVIRONMENT else ""
    return SYSTEM_TEMPLATE.replace("{environment}", section).replace("{instruction}", mirror_instruction(instruction))


def turn_text(state: dict[str, dict[str, float]]) -> str:
    """The text of one user turn: the quantities as JSON, then the reminder (JsonBlockProtocol.turn_text)."""
    return json.dumps(state) + "\n\n" + REMINDER


class InvalidAction(ValueError):
    """An answer without a usable action; its message is the reason."""


def parse_action(answer: str) -> dict[str, dict[str, float]]:
    """The action of an answer: its last fenced json block, checked against SCHEMA (JsonBlockProtocol.check_action).

    PEAR ends an episode on an answer with no valid action; the runner does the same by default."""
    blocks = JSON_BLOCK.findall(answer or "")
    if not blocks:
        raise InvalidAction("the answer has no fenced json block")
    try:
        action = json.loads(blocks[-1])
    except json.JSONDecodeError as exc:
        raise InvalidAction(f"the json block does not parse: {exc}") from exc
    if not isinstance(action, dict) or set(action) != set(SCHEMA):
        raise InvalidAction(f"the json block must map exactly the parts {', '.join(SCHEMA)}")
    for part, quantities in action.items():
        if not isinstance(quantities, dict) or set(quantities) != set(SCHEMA[part]):
            raise InvalidAction(f"{part!r} must give exactly its quantities {', '.join(SCHEMA[part])}")
        for name, value in quantities.items():
            if type(value) not in (int, float) or not abs(value) <= sys.float_info.max:
                raise InvalidAction(f"{part}.{name} must be a finite number")
    return action


def strip_json_blocks(text: str) -> str:
    """Text with its fenced json blocks removed (for lessons, which PEAR may still end with an action)."""
    return JSON_BLOCK.sub("", text or "").strip()


def keyframe_parts(manifest: dict[str, Any], image_part) -> list[dict[str, Any]]:
    """The model-picked key frames as message parts: an intro, each frame's caption with its labelled views, and the
    success criteria. ``image_part(path)`` turns an image file into a content part."""
    parts: list[dict[str, Any]] = [{"type": "text", "text": manifest["intro"]}]
    for frame in manifest["frames"]:
        parts.append({"type": "text", "text": frame["caption"]})
        for view in frame["images"]:
            if view.get("label"):
                parts.append({"type": "text", "text": view["label"]})
            parts.append(image_part(view["image"]))
    if manifest.get("outro"):
        parts.append({"type": "text", "text": manifest["outro"]})
    return parts


def lessons_text(lessons: list[str]) -> str:
    """Lessons from earlier failed attempts, as one block of text for the next attempt's first turn."""
    numbered = "\n\n".join(f"Attempt {i}:\n{text}" for i, text in enumerate(lessons, 1))
    return (
        "You have tried this exact task from this exact starting scene before and did not finish it. These are the "
        "notes you wrote after each earlier attempt, about what you wish you had known at the start:\n\n"
        f"{numbered}\n\nThe scene has been reset to the same starting state. Use these notes in this attempt."
    )


REFLECTION_PROMPT = (
    "This attempt has ended and the task was not completed. The scene will be reset to the same starting state and "
    "you will try again. Write the notes you want to read at the start of the next attempt: what you now know about "
    "this robot, this scene and this task that you wish you had known at the start, and what you will do "
    "differently. Answer in plain text of at most 150 words. Do not write a json block: no action is executed now."
)
