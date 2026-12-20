"""Tests for keyframe_demo without a GPU or LIBERO: the PEAR protocol, the statistics, and a full dry run against a
mock model server and a fake simulator.

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from keyframe_demo import protocol  # noqa: E402
from keyframe_demo.report import mcnemar_exact, wilson  # noqa: E402
from keyframe_demo.tasks_table import LIBERO_10_TASKS  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fake_dataset(folder: Path, task_id: int = 3, demos: int = 4, length: int = 60) -> Path:
    """A tiny HDF5 file shaped like LIBERO-10's official data."""
    import h5py

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    with h5py.File(folder / f"{LIBERO_10_TASKS[task_id][0]}_demo.hdf5", "w") as f:
        for d in range(demos):
            obs = f.create_group(f"data/demo_{d}/obs")
            obs["agentview_rgb"] = rng.integers(0, 255, (length, 128, 128, 3), dtype=np.uint8)
            obs["eye_in_hand_rgb"] = rng.integers(0, 255, (length, 128, 128, 3), dtype=np.uint8)
    return folder


class ProtocolTest(unittest.TestCase):
    GOOD = {"arm": {"x": 1, "y": 0, "z": -2.5, "roll": 0, "pitch": 0, "yaw": 0.1}, "gripper": {"width": -8}}

    def test_parses_the_last_json_block(self):
        answer = "thinking\n```json\n{\"a\": 1}\n```\nfinal\n```json\n" + json.dumps(self.GOOD) + "\n```"
        self.assertEqual(protocol.parse_action(answer), self.GOOD)

    def test_rejects_missing_or_extra_quantities(self):
        for bad in ({"arm": {"x": 1}, "gripper": {"width": 0}}, {**self.GOOD, "head": {"tilt": 0}},
                    {"arm": {**self.GOOD["arm"], "x": "1"}, "gripper": {"width": 0}}):
            with self.assertRaises(protocol.InvalidAction):
                protocol.parse_action("```json\n" + json.dumps(bad) + "\n```")
        with self.assertRaises(protocol.InvalidAction):
            protocol.parse_action("no block here")

    def test_mirrors_left_and_right_like_pear(self):
        self.assertEqual(protocol.mirror_instruction("put the mug on the left plate and the cup to the right"),
                         "put the mug on the right plate and the cup to the left")

    def test_system_prompt_is_pears(self):
        prompt = protocol.system_prompt(LIBERO_10_TASKS[3][1])
        self.assertIn("## ENVIRONMENT", prompt)
        self.assertIn("## TASK\n\nput the black bowl in the bottom drawer", prompt)
        self.assertNotIn("{environment}", prompt)


class StatsTest(unittest.TestCase):
    def test_wilson(self):
        lo, hi = wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=3)
        self.assertAlmostEqual(hi, 0.7634, places=3)
        self.assertEqual(wilson(0, 0), (0.0, 0.0))

    def test_mcnemar_exact(self):
        self.assertAlmostEqual(mcnemar_exact(0, 6), 0.03125)
        self.assertEqual(mcnemar_exact(3, 3), 1.0)
        self.assertEqual(mcnemar_exact(0, 0), 1.0)


class DryRunTest(unittest.TestCase):
    def test_full_pipeline_with_fake_simulator(self):
        from mock_server import serve

        port = free_port()
        server = serve(port)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                data = fake_dataset(Path(tmp) / "data")
                out = Path(tmp) / "run"
                cmd = [sys.executable, "-m", "keyframe_demo.run_demo", "--base-url", f"http://127.0.0.1:{port}/v1",
                       "--model", "mock-pear", "--task-id", "3", "--init-states", "0-3", "--attempts", "2",
                       "--dataset-dir", str(data), "--candidates-per-demo", "8", "--workers", "2",
                       "--max-turns", "40", "--fake-sim", "--output", str(out)]
                done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300,
                                      env={**os.environ, "PYTHONPATH": str(ROOT)})
                self.assertEqual(done.returncode, 0, done.stderr[-3000:])
                records = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
                conditions = {r["condition"] for r in records}
                self.assertEqual(conditions, {"zero_shot", "retries", "keyframes_retries"})
                self.assertFalse([r for r in records if r["status"] == "error"], records)
                manifest = json.loads((out / "keyframes" / "manifest.json").read_text())
                self.assertEqual(manifest["kind"], "keyframes")
                self.assertTrue(manifest["frames"])
                # later attempts in retry conditions carry the earlier attempts' lessons
                later = [r for r in records if r["attempt"] > 1]
                self.assertTrue(all(r["lessons_in"] == r["attempt"] - 1 for r in later))
                report = (out / "report.html").read_text()
                self.assertIn("Dry run with a fake simulator", report)
                self.assertIn("isolates the key frames", report)
                transcript = json.loads((out / "keyframes_retries" / "init00" / "attempt1" /
                                         "transcript.json").read_text())
                first_turn = transcript["messages"][1]["content"]
                self.assertTrue(any("key frames" in p.get("text", "") for p in first_turn))
        finally:
            server.shutdown()


class KeyframeOrderTest(unittest.TestCase):
    def test_stages_come_in_task_order_across_demonstrations(self):
        from keyframe_demo.select_keyframes import in_task_order

        # PEAR's own choice in the pilot: the grasp (demo 1) was shown before the approach (demo 2).
        by_id = {"D1-05": {"sheet": 1, "frame": 64, "length": 242}, "D2-04": {"sheet": 2, "frame": 47, "length": 234},
                 "D2-16": {"sheet": 2, "frame": 233, "length": 234}, "D1-01": {"sheet": 1, "frame": 0, "length": 242}}
        chosen = [{"id": i, "note": "n"} for i in ("D1-05", "D2-16", "D2-04", "D1-01")]
        self.assertEqual([f["id"] for f in in_task_order(chosen, by_id)], ["D1-01", "D2-04", "D1-05", "D2-16"])


if __name__ == "__main__":
    unittest.main()
