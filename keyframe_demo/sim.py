"""One LIBERO-10 episode driven by PEAR actions.

The scene is set up as PEAR evaluates LIBERO (pear/envs/libero/env.py): 512 x 512 frames, both cameras rotated 180
degrees, env seed 7, the trial's LIBERO initial state, 10 settling steps with the gripper open, and a budget of 520
native control steps for libero_10. Each PEAR action is carried out by PEAR's own MotionController, unchanged.

Unlike PEAR's stateless evaluation server, which replays the episode from the start for every action, this keeps the
scene open between actions. The physics is the same; it is just faster on one machine.

``FakeEpisode`` stands in for LIBERO in tests: it needs no simulator and decides nothing about the method.
"""

from __future__ import annotations

import functools
import os
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

FRAME_SIZE = 512
SEED = 7
SETTLE_STEPS = 10
SETTLE_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])  # no motion, gripper open
MAX_STEPS_LIBERO_10 = 520
VIDEO_FPS = 20
VIDEO_VIEW = 256  # each camera's size in the saved video


class LiberoPearEpisode:
    """A LIBERO-10 episode for one initial state; ``open()`` then ``step(action)`` until ``done``."""

    def __init__(self, task_id: int, init_state: int, video_path: Path | None = None,
                 max_steps: int = MAX_STEPS_LIBERO_10) -> None:
        self.task_id, self.init_state, self.max_steps = int(task_id), int(init_state), int(max_steps)
        self.video_path = video_path
        self.scene: Any = None
        self.observation: Any = None
        self.steps = 0
        self.instruction = ""
        self._video = None
        self._frame_n = 0

    def open(self) -> dict[str, Any]:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv

        suite = benchmark.get_benchmark_dict()["libero_10"]()
        self.instruction = str(suite.get_task(self.task_id).language)
        with _permissive_torch_load():  # LIBERO's init-state files predate torch.load's weights_only default
            init = suite.get_task_init_states(self.task_id)[self.init_state]
        self.scene = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(self.task_id),
                                        camera_heights=FRAME_SIZE, camera_widths=FRAME_SIZE, hard_reset=False)
        self.scene.seed(SEED)
        self.scene.reset()
        self.scene.set_init_state(init)
        for _ in range(SETTLE_STEPS):
            self.observation, _, _, _ = self.scene.step(SETTLE_ACTION)
        if self.video_path:
            import imageio.v2 as imageio

            self._video = imageio.get_writer(str(self.video_path), fps=VIDEO_FPS, macro_block_size=1)
            self._record(self.observation)
        # every native step from here on also goes into the video
        native_step = self.scene.step

        def step_and_record(action):
            result = native_step(action)
            self._record(result[0])
            return result

        self.scene.step = step_and_record
        return self._result(done=False, success=False, outcome=None, executed=0)

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        from .pear_controller import MotionController

        budget = self.max_steps - self.steps
        observation, actions, rewards, done, outcome = MotionController(self.scene, self.observation, action).move(
            budget)
        self.observation = observation
        self.steps += len(actions)
        success = bool(done) and sum(rewards) > 0.0  # PEAR's Episode.is_success
        return self._result(done=bool(done) or self.steps >= self.max_steps, success=success, outcome=outcome,
                            executed=len(actions))

    def close(self) -> None:
        if self._video is not None:
            self._video.close()
            self._video = None
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def _result(self, *, done: bool, success: bool, outcome: str | None, executed: int) -> dict[str, Any]:
        from .pear_controller import MotionController

        return {
            "state": MotionController.state(self.scene, self.observation),
            "images": None if done else self.frames(),
            "done": done, "success": success, "outcome": outcome, "executed": executed, "steps": self.steps,
        }

    def frames(self) -> list[Image.Image]:
        """Each camera's frame as PEAR sees it: rotated 180 degrees."""
        return [Image.fromarray(np.ascontiguousarray(self.observation[key][::-1, ::-1], dtype=np.uint8))
                for key in ("agentview_image", "robot0_eye_in_hand_image")]

    def _record(self, observation) -> None:
        if self._video is None:
            return
        self._frame_n += 1
        views = [Image.fromarray(np.ascontiguousarray(observation[k][::-1, ::-1], dtype=np.uint8))
                 .resize((VIDEO_VIEW, VIDEO_VIEW)) for k in ("agentview_image", "robot0_eye_in_hand_image")]
        self._video.append_data(np.concatenate([np.asarray(v) for v in views], axis=1))


@contextmanager
def _permissive_torch_load():
    try:
        import torch
    except ImportError:  # LIBERO without torch reads its init states another way
        yield
        return
    torch_load = torch.load

    @functools.wraps(torch_load)
    def permissive_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return torch_load(*args, **kwargs)

    torch.load = permissive_load
    try:
        yield
    finally:
        torch.load = torch_load


class FakeEpisode:
    """A stand-in for LIBERO in tests and dry runs (``--fake-sim``): it follows the actions' arithmetic and draws
    placeholder frames. Success is random, seeded by the initial state and attempt; it measures nothing."""

    INSTRUCTIONS = {3: "put the black bowl in the bottom drawer of the cabinet and close it"}

    def __init__(self, task_id: int, init_state: int, video_path: Path | None = None,
                 max_steps: int = MAX_STEPS_LIBERO_10, attempt: int = 0) -> None:
        self.task_id, self.init_state, self.max_steps = task_id, init_state, max_steps
        self.instruction = self.INSTRUCTIONS.get(task_id, f"libero_10 task {task_id}")
        self.rng = random.Random(1000 * init_state + attempt)
        self.pose = {"x": 50.0, "y": 0.0, "z": 40.0, "roll": 3.14, "pitch": 0.0, "yaw": 0.0}
        self.width = 8.0
        self.steps = 0
        self.video_path = video_path
        self._success_after = self.rng.randint(4, 30)
        self._actions = 0

    def open(self) -> dict[str, Any]:
        if self.video_path:
            import imageio.v2 as imageio

            with imageio.get_writer(str(self.video_path), fps=4, macro_block_size=1) as video:
                for _ in range(4):
                    video.append_data(np.concatenate([np.asarray(f.resize((VIDEO_VIEW, VIDEO_VIEW)))
                                                      for f in self.frames()], axis=1))
        return self._result(False, False, None, 0)

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        for name, change in action["arm"].items():
            self.pose[name] += float(change)
        if action["gripper"]["width"]:
            self.width = 8.0 if action["gripper"]["width"] > 0 else 0.0
        executed = self.rng.randint(5, 40)
        self.steps += executed
        self._actions += 1
        success = self._actions >= self._success_after and self.rng.random() < 0.5
        done = success or self.steps >= self.max_steps
        return self._result(done, success, "done" if success else "reached", executed)

    def close(self) -> None:
        pass

    def frames(self) -> list[Image.Image]:
        out = []
        for name in ("agentview", "wrist"):
            image = Image.new("RGB", (FRAME_SIZE, FRAME_SIZE), (40, 60, 80) if name == "agentview" else (70, 50, 40))
            ImageDraw.Draw(image).text((16, 16), f"FAKE {name} step {self.steps}", fill="white")
            out.append(image)
        return out

    def _result(self, done, success, outcome, executed) -> dict[str, Any]:
        state = {"arm": {k: round(v, 1 if k in "xyz" else 2) + 0.0 for k, v in self.pose.items()},
                 "gripper": {"width": round(self.width, 1)}}
        return {"state": state, "images": None if done else self.frames(), "done": done, "success": success,
                "outcome": outcome, "executed": executed, "steps": self.steps}
