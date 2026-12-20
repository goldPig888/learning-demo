# Learning from self-picked key frames

Can a reasoning model control a robot better after choosing its own key frames from human demonstrations?

This demo runs PEAR-Fast in the LIBERO simulator. PEAR-Fast is an open 27B reasoning model from MIT Han Lab ([PEAR](https://github.com/mit-han-lab/pear)), built on Qwen3.8-27B and trained with reinforcement learning in simulated robot tasks from LIBERO and RoboDojo, with no demonstrations.

The demo compares three conditions from the same starting scenes:

| Condition | What the model gets |
|---|---|
| `zero_shot` | One attempt |
| `retries` | Up to 3 attempts. After each failure it writes notes for its next attempt |
| `keyframes_retries` | The same retries, plus key frames it picked from demonstrations |

**The comparison that matters is `retries` against `keyframes_retries`**, because the key frames are the only difference. Nobody picks the frames by hand: the model sees 32 evenly spaced frames from 2 demonstrations, keeps up to 6, and writes a note on each.

**[Watch the rollouts and read the model's reasoning](https://goldpig888.github.io/learning-demo/)**

## Quick check (no GPU)

This runs the whole pipeline with a stand-in model and simulator:

```bash
pip install numpy pillow h5py openai
python -m unittest discover -s tests -v
```

## Run it

You need Linux, Python 3.12, and an NVIDIA GPU with 80 GB of memory (I used one H100).

**1. Install the simulator and download the demonstrations (1.3 GB)**

```bash
git clone https://github.com/goldPig888/learning-demo.git && cd learning-demo
scripts/setup.sh
source .venv/bin/activate
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --include "libero_10/KITCHEN_SCENE4_*" --local-dir data/libero
```

If `setup.sh` says `ensurepip is not available`, run `sudo apt install python3.12-venv`, or point it at a conda Python with `PYTHON=/path/to/python3.12 scripts/setup.sh`.

**2. Check the simulator.** It should print `"passed": true`.

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m keyframe_demo.check_sim --task-id 3 --init-state 0
```

**3. Serve the model**, in a second terminal and its own environment. The weights are about 56 GB.

```bash
python3.12 -m venv .venv-vllm && source .venv-vllm/bin/activate
pip install vllm==0.28.0
scripts/serve_pear.sh
```

If vLLM says it can't find `nvcc`, install the CUDA toolkit or set `CUDA_HOME` to it.

**4. Run the demo**, back in the first terminal:

```bash
python -m keyframe_demo.run_demo --base-url http://127.0.0.1:8000/v1 --model qwen3_8_27b \
  --task-id 3 --init-states 0 --attempts 3 --workers 3 \
  --dataset-dir data/libero/libero_10 --output outputs/first_run
```

Open `outputs/first_run/report.html` for the results, the key frames and the videos. Each attempt's full reasoning is in its `transcript.json`.

Attempts averaged about 35 minutes on one H100 with up to three running at once, so one starting scene can take a couple of hours. For more scenes, use `--init-states 0-9`. Each run needs a new `--output` folder.

## Example results

Task 3, "put the black bowl in the bottom drawer of the cabinet and close it", from one starting scene (`--init-states 0`):

| Condition | Attempt 1 | Attempt 2 | Attempt 3 |
|---|---|---|---|
| One attempt | Failed, 22 min | – | – |
| Retries | Failed, 29 min | Failed, 39 min | **Solved, 61 min** |
| Retries + key frames | Failed, 26 min | **Solved, 35 min** | – |

The model's answers vary from run to run, so yours may come out differently. In this run, key frames were grouped by demonstration; the code now shows them in task order. Because PEAR was trained on LIBERO tasks, including this benchmark, these results don't measure performance on unseen tasks.

## Useful options

| Option | Default | Meaning |
|---|---|---|
| `--task-id` | | LIBERO-10 task, 0 to 9. Other tasks need their own demonstration file |
| `--init-states` | `0-9` | Starting scenes, such as `0-4` or `0,3,7` |
| `--attempts` | 3 | Most attempts per scene |
| `--num-demos` | 2 | Demonstrations the model picks from |
| `--max-keyframes` | 6 | Most key frames it may keep |
| `--keyframes` | | Reuse an earlier run's `keyframes/manifest.json` |

## Code

| File in `keyframe_demo/` | What it does |
|---|---|
| `select_keyframes.py` | The model picks its key frames |
| `run_demo.py` | Runs the conditions, attempts and notes |
| `protocol.py`, `client.py` | Build PEAR's prompts and talk to the server |
| `sim.py`, `pear_controller.py` | Run LIBERO and carry out each move |
| `report.py` | Builds `report.html` |

`pear_controller.py` and the two prompt files come from PEAR, under the Apache 2.0 license in `keyframe_demo/LICENSE-PEAR`.
