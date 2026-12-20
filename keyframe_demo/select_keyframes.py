"""The model picks its own key frames from recorded demonstrations of the task.

The model is shown numbered candidate frames from a few human demonstrations (LIBERO-10's official HDF5 data), both
cameras side by side and oriented as it will see them live. It answers with the frames that would help it most, a
note on each about what to check at that stage, and the task's success criteria in its own words. Nothing about the
choice is hand-picked: the candidates are sampled uniformly in time, and the model decides.

The result is ``manifest.json`` with the chosen frames, the model's notes and its success criteria.

    python -m keyframe_demo.select_keyframes --task-id 3 --dataset-dir data/libero/libero_10 \
        --base-url http://localhost:8000/v1 --model qwen3_8_27b --output outputs/keyframes_task03
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .client import ChatClient, image_part
from .protocol import JSON_BLOCK, mirror_instruction
from .tasks_table import LIBERO_10_TASKS

TILE_VIEW = 192  # each camera's size in a candidate tile
LABEL_H = 26
COLUMNS = 4
SAVED_VIEW = 256  # each camera's size in a saved key frame
FPS = 20  # LIBERO's control rate: frame index / 20 = seconds


def orient(agentview: np.ndarray, wrist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Demonstration frames oriented as PEAR sees its live cameras: both rotated 180 degrees."""
    return agentview[::-1, ::-1], wrist[::-1, ::-1]


def task_name_and_instruction(task_id: int) -> tuple[str, str]:
    """LIBERO-10's task name (its HDF5 file stem) and instruction."""
    return LIBERO_10_TASKS[task_id]


def load_candidates(dataset_dir: Path, task_id: int, num_demos: int, per_demo: int,
                    seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Uniformly spaced candidate frames from ``num_demos`` randomly chosen demonstrations."""
    import h5py

    name, _ = task_name_and_instruction(task_id)
    source = Path(dataset_dir) / f"{name}_demo.hdf5"
    candidates: list[dict[str, Any]] = []
    with h5py.File(source, "r") as f:
        demo_ids = sorted(int(k.split("_")[1]) for k in f["data"].keys())
        chosen = random.Random(seed).sample(demo_ids, num_demos)
        for d, demo_id in enumerate(chosen, 1):
            obs = f["data"][f"demo_{demo_id}"]["obs"]
            agent, wrist = obs["agentview_rgb"][()], obs["eye_in_hand_rgb"][()]
            for c, idx in enumerate(np.linspace(0, len(agent) - 1, per_demo).round().astype(int).tolist(), 1):
                a, w = orient(agent[idx], wrist[idx])
                candidates.append({"id": f"D{d}-{c:02d}", "demo": demo_id, "sheet": d, "frame": idx,
                                   "seconds": round(idx / FPS, 2), "length": len(agent),
                                   "agentview": np.ascontiguousarray(a), "wrist": np.ascontiguousarray(w)})
    source_info = {"source": str(source), "demo_ids": chosen, "candidates_per_demo": per_demo,
                   "sampling": "demos uniform at random without replacement; frames uniform in time, first and last "
                               "included", "seed": seed}
    return candidates, source_info


def contact_sheet(candidates: list[dict[str, Any]], title: str) -> Image.Image:
    """Numbered tiles in time order: agentview left, wrist right, label above."""
    rows = -(-len(candidates) // COLUMNS)
    tile_w, tile_h = 2 * TILE_VIEW, TILE_VIEW + LABEL_H
    sheet = Image.new("RGB", (COLUMNS * tile_w, rows * tile_h + 32), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 9), title, fill="black")
    for n, c in enumerate(candidates):
        x, y = (n % COLUMNS) * tile_w, 32 + (n // COLUMNS) * tile_h
        for v, key in enumerate(("agentview", "wrist")):
            view = Image.fromarray(c[key]).resize((TILE_VIEW, TILE_VIEW), Image.Resampling.LANCZOS)
            sheet.paste(view, (x + v * TILE_VIEW, y + LABEL_H))
        draw.rectangle([x, y, x + tile_w - 1, y + LABEL_H - 1], fill=(235, 235, 235))
        draw.text((x + 6, y + 7), f"{c['id']}   t = {c['seconds']:.1f} s", fill="black")
    return sheet


def selection_prompt(instruction: str, max_frames: int, sheet_n: int) -> str:
    return (
        f"Soon you will control a robot arm to do this task: \"{instruction}\".\n\n"
        f"Before you start, study {sheet_n} recorded demonstration{'s' if sheet_n != 1 else ''} of the same task, "
        "done successfully by a human operator with the same robot. Each sheet is one demonstration, its frames "
        "sampled evenly in time and numbered in order (D1-01, D1-02, ...). In every frame the fixed agentview camera "
        f"is on the left and the wrist camera on the right, rotated exactly as your live camera frames will be.\n\n"
        f"Choose the frames, at most {max_frames}, that would help you most during your own attempt: for example "
        "how the gripper approaches and grasps the object, how the object is held, the alignment just before "
        "placing, the motions that change the scene, and what the finished state looks like. You will be shown the "
        "frames you choose, with your notes, at the start of your attempt; you will not see the others again.\n\n"
        "For each chosen frame write a note: what it shows, and what you should check in your own camera images at "
        "that stage. Then write the task's success criteria: what your cameras must show when the task is done.\n\n"
        "End your response with one json block in exactly this form:\n"
        "```json\n{\"frames\": [{\"id\": \"D1-05\", \"note\": \"...\"}], \"success_criteria\": \"...\"}\n```"
    )


def parse_selection(answer: str, ids: set[str], max_frames: int) -> tuple[list[dict[str, str]], str]:
    blocks = JSON_BLOCK.findall(answer or "")
    if not blocks:
        raise ValueError("no fenced json block")
    data = json.loads(blocks[-1])
    frames, seen = [], set()
    for item in data.get("frames", []):
        fid, note = str(item.get("id", "")).strip(), str(item.get("note", "")).strip()
        if fid in ids and fid not in seen and note:
            seen.add(fid)
            frames.append({"id": fid, "note": note})
    if not frames:
        raise ValueError("no valid frame ids with notes")
    return frames[:max_frames], str(data.get("success_criteria", "")).strip()


def in_task_order(chosen: list[dict[str, str]], by_id: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    """Chosen frames by how far through their own demonstration they are, so the task's stages come in order
    even when the model picked from several demonstrations."""
    def progress(item: dict[str, str]) -> tuple[float, int]:
        c = by_id[item["id"]]
        return c["frame"] / max(c["length"] - 1, 1), c["sheet"]
    return sorted(chosen, key=progress)


def select(client: ChatClient, task_id: int, dataset_dir: Path, output: Path, *,
           num_demos: int = 2, per_demo: int = 16, max_frames: int = 6, seed: int = 42,
           attempts: int = 3) -> Path:
    """Runs the selection and writes ``output/manifest.json``; returns its path."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    _, instruction = task_name_and_instruction(task_id)
    shown = mirror_instruction(instruction)
    candidates, source_info = load_candidates(dataset_dir, task_id, num_demos, per_demo, seed)

    parts: list[dict[str, Any]] = [{"type": "text", "text": selection_prompt(shown, max_frames, num_demos)}]
    for d in range(1, num_demos + 1):
        sheet = contact_sheet([c for c in candidates if c["sheet"] == d], f"Demonstration {d}")
        sheet_path = output / f"candidates_demo{d}.png"
        sheet.save(sheet_path)
        parts += [{"type": "text", "text": f"Demonstration {d}:"}, image_part(sheet)]

    messages: list[dict[str, Any]] = [{"role": "user", "content": parts}]
    ids = {c["id"] for c in candidates}
    log: list[dict[str, Any]] = []
    for attempt in range(1, attempts + 1):
        reply = client.chat(messages)
        log.append({"attempt": attempt, "answer": reply.answer, "reasoning": reply.reasoning,
                    "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens,
                    "seconds": reply.seconds})
        try:
            chosen, criteria = parse_selection(reply.answer, ids, max_frames)
            break
        except (ValueError, json.JSONDecodeError) as exc:
            messages += [ChatClient.assistant_message(reply), {"role": "user", "content": (
                f"That answer could not be used ({exc}). End your response with one json block in the requested "
                "form, using frame ids from the sheets.")}]
    else:
        (output / "selection_log.json").write_text(json.dumps(log, indent=2))
        raise RuntimeError(f"the model gave no usable selection in {attempts} tries; see selection_log.json")

    by_id = {c["id"]: c for c in candidates}
    chosen = in_task_order(chosen, by_id)
    frames = []
    for k, item in enumerate(chosen, 1):
        c = by_id[item["id"]]
        views = []
        for key in ("agentview", "wrist"):
            path = output / f"key{k:02d}_{item['id']}_{key}.png"
            Image.fromarray(c[key]).resize((SAVED_VIEW, SAVED_VIEW), Image.Resampling.LANCZOS).save(path)
            views.append({"label": f"[{key}]", "image": str(path),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        frames.append({"id": item["id"], "demo_id": c["demo"], "frame_index": c["frame"], "seconds": c["seconds"],
                       "caption": f"Key frame {k} of {len(chosen)} (demonstration {c['sheet']}, t = "
                                  f"{c['seconds']:.1f} s of {c['length'] / FPS:.1f} s). Your note: {item['note']}",
                       "note": item["note"], "images": views})

    manifest = {
        "kind": "keyframes", "task_id": task_id, "instruction": instruction,
        "intro": ("Before this attempt you studied recorded human demonstrations of this same task and picked these "
                  "key frames, with the notes you wrote on each. They are from earlier recordings, not your live "
                  "cameras: objects in your scene may be placed differently. Use them to know what each stage should "
                  "look like, and act on your live observations."),
        "frames": frames,
        "outro": f"The success criteria you wrote: {criteria}" if criteria else "",
        "success_criteria": criteria,
        "selection": {"model": client.model, "base_url": client.base_url, "max_frames": max_frames,
                      "candidate_count": len(candidates), "chosen_ids": [f["id"] for f in chosen],
                      "selection_tries": len(log), **source_info},
    }
    (output / "selection_log.json").write_text(json.dumps(log, indent=2))
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task-id", type=int, required=True, choices=range(10))
    parser.add_argument("--dataset-dir", type=Path, required=True, help="folder with LIBERO-10 *_demo.hdf5 files")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, e.g. http://host:8000/v1")
    parser.add_argument("--model", required=True, help="served model name (PEAR's server: qwen3_8_27b)")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--no-vllm", action="store_true", help="omit vLLM-only request fields (non-vLLM endpoints)")
    parser.add_argument("--num-demos", type=int, default=2)
    parser.add_argument("--candidates-per-demo", type=int, default=16)
    parser.add_argument("--max-frames", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    client = ChatClient(args.base_url, args.model, api_key_env=args.api_key_env, vllm=not args.no_vllm)
    path = select(client, args.task_id, args.dataset_dir, args.output,
                  num_demos=args.num_demos, per_demo=args.candidates_per_demo, max_frames=args.max_frames,
                  seed=args.seed)
    print(path)


if __name__ == "__main__":
    main()
