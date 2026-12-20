"""Checks the simulator side alone, with no model: opens one LIBERO-10 scene as PEAR sees it, carries out one small
PEAR action with PEAR's controller, and saves the frames and a short video.

    python -m keyframe_demo.check_sim --task-id 3 --init-state 0 --output outputs/check_sim

Prints one JSON line ending in "passed": true when the scene opened, the arm moved as asked and frames rendered.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .protocol import mirror_instruction, turn_text
from .sim import LiberoPearEpisode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task-id", type=int, default=3)
    parser.add_argument("--init-state", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/check_sim"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    episode = LiberoPearEpisode(args.task_id, args.init_state, args.output / "rollout.mp4")
    try:
        first = episode.open()
        for name, frame in zip(("agentview", "wrist"), first["images"]):
            frame.save(args.output / f"start_{name}.png")
        # lift 3 cm and leave everything else as it is
        action = {"arm": {"x": 0, "y": 0, "z": 3.0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}
        after = episode.step(action)
        for name, frame in zip(("agentview", "wrist"), after["images"] or []):
            frame.save(args.output / f"after_{name}.png")
        lifted = after["state"]["arm"]["z"] - first["state"]["arm"]["z"]
        report = {"instruction_as_pear_reads_it": mirror_instruction(episode.instruction),
                  "first_turn_text": turn_text(first["state"]), "lift_cm": round(lifted, 2),
                  "outcome": after["outcome"], "native_steps": after["executed"],
                  "passed": bool(after["images"]) and 2.0 < lifted < 4.0}
    finally:
        episode.close()
    print(json.dumps(report))


if __name__ == "__main__":
    main()
