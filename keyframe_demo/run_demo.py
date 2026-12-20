"""Do model-picked key frames help a robot policy beyond simply trying again?

Runs the same task and initial states under three conditions, with the same served model:

  zero_shot          one attempt, PEAR's own prompt and nothing else
  retries            up to N attempts; after each failure the model writes what it wishes it had known, and the
                     next attempt starts from the same scene with those notes
  keyframes_retries  the same retries, plus the key frames the model picked from demonstrations (and its success
                     criteria), shown once at the start of every attempt

``retries`` against ``keyframes_retries`` is the comparison that matters: equal attempts, equal lessons, and the only
difference is the key frames. ``keyframes`` (one attempt with key frames) can be added with ``--conditions``.

    python -m keyframe_demo.run_demo --base-url http://localhost:8000/v1 --model qwen3_8_27b \
        --task-id 3 --init-states 0-9 --attempts 3 --dataset-dir data/libero/libero_10 \
        --workers 4 --output outputs/pear_task03

Everything lands in ``--output``: results.jsonl (one line per attempt), summary.json, report.html, and per attempt a
transcript and a video. ``--fake-sim`` runs the whole pipeline without LIBERO, to check an install or a model server.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from . import protocol
from .client import ChatClient, image_part

CONDITIONS = ("zero_shot", "retries", "keyframes_retries", "keyframes")
USES_KEYFRAMES = {"keyframes_retries", "keyframes"}
RETRIES = {"retries", "keyframes_retries"}
LESSON_CHARS = 1500  # lessons longer than this are cut, so later attempts' prompts stay bounded


def parse_states(text: str) -> list[int]:
    """'0-9' or '0,3,7' or '0-4,10' -> sorted initial-state ids."""
    out: set[int] = set()
    for piece in text.split(","):
        a, _, b = piece.strip().partition("-")
        out.update(range(int(a), int(b or a) + 1))
    states = sorted(out)
    if not states or states[0] < 0 or states[-1] > 49:
        raise argparse.ArgumentTypeError("initial states must be within 0-49")
    return states


def first_turn(result: dict[str, Any], keyframes: dict[str, Any] | None, lessons: list[str]) -> list[dict]:
    """The first user turn: key frames and lessons when given, then PEAR's usual observation."""
    parts: list[dict[str, Any]] = []
    if keyframes:
        parts += protocol.keyframe_parts(keyframes, image_part)
    if lessons:
        parts.append({"type": "text", "text": protocol.lessons_text(lessons)})
    return parts + observation_parts(result)


def observation_parts(result: dict[str, Any]) -> list[dict]:
    parts: list[dict[str, Any]] = [{"type": "text", "text": protocol.turn_text(result["state"])}]
    for name, frame in zip(protocol.CAMERAS, result["images"]):
        parts += [{"type": "text", "text": f"[{name}]"}, image_part(frame)]
    return parts


def text_only(content: Any) -> Any:
    """A message's content for the transcript, its images replaced by a marker (the video holds the frames)."""
    if isinstance(content, str):
        return content
    return [p if p.get("type") == "text" else {"type": "image", "omitted": True} for p in content]


def run_attempt(client: ChatClient, cfg: dict[str, Any], condition: str, init_state: int, attempt: int,
                keyframes: dict[str, Any] | None, lessons: list[str], folder: Path) -> dict[str, Any]:
    """One episode from the initial state; returns its record (with the lessons it wrote, if asked)."""
    from .sim import FakeEpisode, LiberoPearEpisode

    folder.mkdir(parents=True, exist_ok=True)
    video = folder / "rollout.mp4"
    if cfg["fake_sim"]:
        episode = FakeEpisode(cfg["task_id"], init_state, video, cfg["max_steps"], attempt=attempt)
    else:
        episode = LiberoPearEpisode(cfg["task_id"], init_state, video, cfg["max_steps"])
    record: dict[str, Any] = {"condition": condition, "init_state": init_state, "attempt": attempt,
                              "keyframes": keyframes is not None, "lessons_in": len(lessons)}
    turns: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = []
    status, tokens_in, tokens_out, start = "failure", 0, 0, time.monotonic()
    try:
        result = episode.open()
        messages = [{"role": "system", "content": protocol.system_prompt(episode.instruction)},
                    {"role": "user", "content": first_turn(result, keyframes, lessons)}]
        parse_failures = 0
        while True:
            if len(turns) >= cfg["max_turns"]:
                status = "turn_limit"
                break
            try:
                reply = client.chat(messages)
            except Exception as exc:  # the server refused or failed
                text = str(exc).lower()
                status = "context_full" if any(m in text for m in ("maximum context length", "max_model_len",
                                                                   "context length")) else "api_error"
                record["error"] = str(exc)[:500]
                break
            tokens_in, tokens_out = reply.prompt_tokens, tokens_out + reply.completion_tokens
            messages.append(ChatClient.assistant_message(reply))
            turn = {"turn": len(turns) + 1, "reasoning": reply.reasoning, "answer": reply.answer,
                    "finish_reason": reply.finish_reason, "seconds": reply.seconds,
                    "completion_tokens": reply.completion_tokens}
            turns.append(turn)
            try:
                action = protocol.parse_action(reply.answer)
            except protocol.InvalidAction as exc:
                turn["invalid_action"] = str(exc)
                parse_failures += 1
                if parse_failures > cfg["parse_retries"]:
                    status = "parse_error"  # PEAR ends an episode on an answer without a valid action
                    break
                messages.append({"role": "user", "content": f"No action was executed: {exc}. "
                                                            + protocol.REMINDER.split(". ", 1)[1]})
                continue
            result = episode.step(action)
            turn.update(action=action, outcome=result["outcome"], executed=result["executed"],
                        steps=result["steps"], state=result["state"])
            if result["success"]:
                status = "success"
                break
            if result["done"]:
                status = "failure"  # the step budget is spent
                break
            messages.append({"role": "user", "content": observation_parts(result)})
        # notes for the next attempt: the model looks at where it ended and says what it wishes it had known
        if status != "success" and cfg["write_lessons"] and messages:
            messages.append({"role": "user", "content": [
                {"type": "text", "text": protocol.REFLECTION_PROMPT + "\n\nWhere the robot ended:"},
                *[p for name, frame in zip(protocol.CAMERAS, episode.frames())
                  for p in ({"type": "text", "text": f"[{name}]"}, image_part(frame))]]})
            try:
                reply = client.chat(messages)
                lesson = protocol.strip_json_blocks(reply.answer) or protocol.strip_json_blocks(reply.reasoning)[-600:]
                record["lesson"] = lesson[:LESSON_CHARS].strip()
                messages.append(ChatClient.assistant_message(reply))
            except Exception as exc:
                record["lesson_error"] = str(exc)[:300]
        record["steps"] = getattr(episode, "steps", 0)
    except Exception:
        status = "error"
        record["error"] = traceback.format_exc()[-2000:]
    finally:
        episode.close()
    record.update(status=status, success=status == "success", turns=len(turns), last_prompt_tokens=tokens_in,
                  completion_tokens=tokens_out, seconds=round(time.monotonic() - start, 1),
                  video=str(video.relative_to(cfg["output"])) if video.exists() else None,
                  transcript=str((folder / "transcript.json").relative_to(cfg["output"])))
    (folder / "transcript.json").write_text(json.dumps({
        "record": record, "messages": [{**m, "content": text_only(m["content"])} for m in messages],
        "turns": turns}, indent=1, default=str))
    return record


def run_job(cfg: dict[str, Any], condition: str, init_state: int) -> list[dict[str, Any]]:
    """Every attempt of one condition on one initial state, in order (retries need the earlier lessons)."""
    client = ChatClient(cfg["base_url"], cfg["model"], api_key_env=cfg["api_key_env"], vllm=cfg["vllm"],
                        max_tokens=cfg["max_tokens"], temperature=cfg["temperature"], top_p=cfg["top_p"])
    keyframes = json.loads(Path(cfg["keyframes"]).read_text()) if condition in USES_KEYFRAMES else None
    attempts = cfg["attempts"] if condition in RETRIES else 1
    records, lessons = [], []
    for attempt in range(1, attempts + 1):
        job = {**cfg, "write_lessons": condition in RETRIES and attempt < attempts}
        folder = Path(cfg["output"]) / condition / f"init{init_state:02d}" / f"attempt{attempt}"
        record = run_attempt(client, job, condition, init_state, attempt, keyframes, lessons, folder)
        records.append(record)
        if record["success"]:
            break
        if record.get("lesson"):
            lessons.append(record["lesson"])
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, e.g. http://host:8000/v1")
    parser.add_argument("--model", required=True, help="served model name (PEAR's server: qwen3_8_27b)")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="variable holding the key, if any")
    parser.add_argument("--no-vllm", action="store_true", help="omit vLLM-only request fields")
    parser.add_argument("--task-id", type=int, default=3, choices=range(10))
    parser.add_argument("--init-states", type=parse_states, default=parse_states("0-9"))
    parser.add_argument("--conditions", default="zero_shot,retries,keyframes_retries",
                        help=f"comma-separated, from {', '.join(CONDITIONS)}")
    parser.add_argument("--attempts", type=int, default=3, help="attempts per initial state in retry conditions")
    parser.add_argument("--keyframes", type=Path, help="manifest from select_keyframes (else made from --dataset-dir)")
    parser.add_argument("--dataset-dir", type=Path, help="LIBERO-10 HDF5 folder, to pick key frames first")
    parser.add_argument("--num-demos", type=int, default=2)
    parser.add_argument("--candidates-per-demo", type=int, default=16)
    parser.add_argument("--max-keyframes", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=520, help="native control steps per episode (PEAR: 520)")
    parser.add_argument("--max-turns", type=int, default=150, help="model turns per episode, a safety cap")
    parser.add_argument("--max-tokens", type=int, help="output tokens per answer (default: the server's limit)")
    parser.add_argument("--parse-retries", type=int, default=0,
                        help="answers without a valid action tolerated per episode (PEAR: 0)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--workers", type=int, default=1, help="episodes in parallel (each runs its own simulator)")
    parser.add_argument("--fake-sim", action="store_true", help="no LIBERO: check the pipeline and the model server")
    parser.add_argument("--output", type=Path, required=True, help="a new directory for this run")
    args = parser.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        parser.error(f"unknown conditions: {', '.join(sorted(unknown))}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)  # a run is never resumed into: results stay one protocol

    keyframes = args.keyframes
    if USES_KEYFRAMES & set(conditions) and not keyframes:
        if not args.dataset_dir:
            parser.error("key-frame conditions need --keyframes or --dataset-dir")
        from .select_keyframes import select

        print("[keyframes] the model is choosing key frames from the demonstrations ...", file=sys.stderr, flush=True)
        client = ChatClient(args.base_url, args.model, api_key_env=args.api_key_env, vllm=not args.no_vllm,
                            max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p)
        keyframes = select(client, args.task_id, args.dataset_dir, output / "keyframes",
                           num_demos=args.num_demos, per_demo=args.candidates_per_demo,
                           max_frames=args.max_keyframes)
        print(f"[keyframes] {keyframes}", file=sys.stderr, flush=True)

    cfg = {"base_url": args.base_url, "model": args.model, "api_key_env": args.api_key_env, "vllm": not args.no_vllm,
           "task_id": args.task_id, "attempts": args.attempts, "keyframes": str(keyframes) if keyframes else None,
           "max_steps": args.max_steps, "max_turns": args.max_turns, "max_tokens": args.max_tokens,
           "parse_retries": args.parse_retries, "temperature": args.temperature, "top_p": args.top_p,
           "fake_sim": args.fake_sim, "output": output}
    protocol_record = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()},
                       "conditions": conditions, "init_states": args.init_states, "workers": args.workers,
                       "prompt": "PEAR's own (keyframe_demo/pear_system_prompt.md, pear_libero_environment.md)",
                       "simulator": "fake (no LIBERO)" if args.fake_sim else
                       "LIBERO-10, PEAR's MotionController, 512 px frames rotated 180, env seed 7",
                       "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (output / "protocol.json").write_text(json.dumps(protocol_record, indent=2))

    # initial states outermost, so a run stopped early still covers every condition on the same states
    jobs = [(condition, state) for state in args.init_states for condition in conditions]
    results_path = output / "results.jsonl"
    print(f"[run] {len(jobs)} jobs ({len(conditions)} conditions x {len(args.init_states)} initial states), "
          f"{args.workers} in parallel -> {output}", file=sys.stderr, flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_job, cfg, c, s): (c, s) for c, s in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            condition, state = futures[future]
            try:
                records = future.result()
            except Exception as exc:
                records = [{"condition": condition, "init_state": state, "attempt": 1, "status": "error",
                            "success": False, "error": repr(exc)}]
            with results_path.open("a") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            outcome = next((f"success on attempt {r['attempt']}" for r in records if r["success"]),
                           f"no success ({records[-1]['status']})")
            print(f"[{n}/{len(jobs)}] {condition} init {state:02d}: {outcome}", file=sys.stderr, flush=True)

    from .report import build_report

    report = build_report(output)
    print(f"[done] {report}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
