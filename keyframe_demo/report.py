"""One self-contained HTML page from a run folder: success rates with 95% intervals, the paired comparison that
isolates the key frames, the frames the model picked and why, and every attempt with its video.

    python -m keyframe_demo.report outputs/pear_task03
"""

from __future__ import annotations

import base64
import html
import json
import math
import sys
from pathlib import Path
from typing import Any

LABELS = {"zero_shot": "Zero-shot", "retries": "Retries only", "keyframes_retries": "Key frames + retries",
          "keyframes": "Key frames, one attempt"}
COLORS = {"zero_shot": "#8a8f98", "retries": "#4f7cac", "keyframes_retries": "#d0773a", "keyframes": "#b8a13a"}
ORDER = ["zero_shot", "keyframes", "retries", "keyframes_retries"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: discordant pairs b and c under Binomial(b + c, 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(folder: Path) -> tuple[dict, list[dict], dict | None]:
    protocol = json.loads((folder / "protocol.json").read_text())
    records = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines() if line.strip()] \
        if (folder / "results.jsonl").exists() else []
    manifest = None
    if protocol.get("keyframes") and Path(protocol["keyframes"]).exists():
        manifest = json.loads(Path(protocol["keyframes"]).read_text())
    return protocol, records, manifest


def by_state(records: list[dict]) -> dict[str, dict[int, list[dict]]]:
    out: dict[str, dict[int, list[dict]]] = {}
    for r in records:
        out.setdefault(r["condition"], {}).setdefault(r["init_state"], []).append(r)
    for states in out.values():
        for attempts in states.values():
            attempts.sort(key=lambda r: r.get("attempt", 1))
    return out


def stats(grouped: dict[str, dict[int, list[dict]]]) -> dict[str, dict[str, Any]]:
    out = {}
    for condition, states in grouped.items():
        n = len(states)
        first = sum(1 for a in states.values() if a and a[0].get("success"))
        anyk = sum(1 for a in states.values() if any(r.get("success") for r in a))
        attempts = [next(r["attempt"] for r in a if r.get("success")) for a in states.values()
                    if any(r.get("success") for r in a)]
        all_attempts = [r for a in states.values() for r in a]
        out[condition] = {
            "n": n, "first": first, "any": anyk, "first_ci": wilson(first, n), "any_ci": wilson(anyk, n),
            "mean_attempts_to_success": round(sum(attempts) / len(attempts), 2) if attempts else None,
            "attempts_run": len(all_attempts),
            "mean_turns": round(sum(r.get("turns", 0) for r in all_attempts) / max(1, len(all_attempts)), 1),
            "statuses": {s: sum(1 for r in all_attempts if r.get("status") == s)
                         for s in sorted({r.get("status") for r in all_attempts})},
        }
    return out


def paired(grouped, a: str, b: str, key: str = "any") -> dict[str, Any] | None:
    """Per initial state, did condition a / b succeed? Counts of each pair and the exact McNemar test."""
    if a not in grouped or b not in grouped:
        return None
    shared = sorted(set(grouped[a]) & set(grouped[b]))
    if not shared:
        return None

    def ok(attempts):
        return bool(attempts and attempts[0].get("success")) if key == "first" else any(
            r.get("success") for r in attempts)

    pairs = [(ok(grouped[a][s]), ok(grouped[b][s])) for s in shared]
    both = sum(x and y for x, y in pairs)
    only_a = sum(x and not y for x, y in pairs)
    only_b = sum(y and not x for x, y in pairs)
    neither = sum(not x and not y for x, y in pairs)
    return {"n": len(shared), "both": both, "only_a": only_a, "only_b": only_b, "neither": neither,
            "p": mcnemar_exact(only_a, only_b)}


def bar_chart(st: dict[str, dict], key: str, title: str) -> str:
    conditions = [c for c in ORDER if c in st]
    width, height, left, bottom, top = 520, 240, 46, 40, 30
    bar_w = min(90, (width - left - 20) / max(1, len(conditions)) - 24)
    svg = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
           f'<text x="{left}" y="18" class="ct">{html.escape(title)}</text>']
    plot_h = height - bottom - top
    for t in (0, 25, 50, 75, 100):
        y = top + plot_h * (1 - t / 100)
        svg.append(f'<line x1="{left}" x2="{width - 10}" y1="{y}" y2="{y}" class="grid"/>'
                   f'<text x="{left - 6}" y="{y + 4}" class="ax" text-anchor="end">{t}%</text>')
    for i, c in enumerate(conditions):
        s = st[c]
        rate = s[key] / s["n"] if s["n"] else 0
        lo, hi = s[f"{key}_ci"]
        x = left + 20 + i * (bar_w + 24)
        y = top + plot_h * (1 - rate)
        svg.append(f'<rect x="{x}" y="{y}" width="{bar_w}" height="{top + plot_h - y}" fill="{COLORS[c]}" rx="3"/>')
        cx = x + bar_w / 2
        y_lo, y_hi = top + plot_h * (1 - lo), top + plot_h * (1 - hi)
        svg.append(f'<line x1="{cx}" x2="{cx}" y1="{y_lo}" y2="{y_hi}" class="ci"/>'
                   f'<line x1="{cx - 8}" x2="{cx + 8}" y1="{y_lo}" y2="{y_lo}" class="ci"/>'
                   f'<line x1="{cx - 8}" x2="{cx + 8}" y1="{y_hi}" y2="{y_hi}" class="ci"/>')
        # the count sits inside the bar, clear of the whisker; on a short bar, just above it
        inside = top + plot_h - y > 34
        label_y = top + plot_h - 10 if inside else y - 6
        svg.append(f'<text x="{x + 8}" y="{label_y}" class="val" fill="{"#fff" if inside else "#1d2430"}"'
                   f' style="fill:{"#fff" if inside else "#1d2430"}">{s[key]}/{s["n"]}</text>')
        svg.append(f'<text x="{cx}" y="{height - 20}" class="ax" text-anchor="middle">'
                   f'{html.escape(LABELS[c])}</text>')
    svg.append("</svg>")
    return "".join(svg)


def embed(path: str) -> str:
    try:
        return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()
    except OSError:
        return ""


def esc(text: Any) -> str:
    return html.escape(str(text if text is not None else ""))


def build_report(folder: Path) -> Path:
    folder = Path(folder).resolve()
    protocol, records, manifest = load(folder)
    grouped = by_state(records)
    st = stats(grouped)
    key_pair = paired(grouped, "keyframes_retries", "retries")
    first_pair = paired(grouped, "keyframes_retries", "retries", key="first")
    attempts = protocol.get("attempts", 1)
    fake = protocol.get("fake_sim")

    head = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model-picked key frames on LIBERO-10 task {protocol.get('task_id')}</title><style>
:root{{--ink:#1d2430;--muted:#5d6675;--line:#e3e6ea;--bg:#fbfbfa;--card:#fff;--accent:#d0773a}}
*{{box-sizing:border-box}}body{{margin:0;font:15px/1.55 Inter,system-ui,-apple-system,Segoe UI,sans-serif;
color:var(--ink);background:var(--bg)}}main{{max-width:1080px;margin:0 auto;padding:40px 24px 80px}}
h1{{font-size:28px;line-height:1.2;margin:0 0 6px}}h2{{font-size:19px;margin:44px 0 12px}}
.sub{{color:var(--muted);margin:0 0 24px}}.card{{background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:18px 20px}}.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));
gap:16px}}svg{{width:100%;height:auto}}.ct{{font-size:13px;font-weight:600;fill:var(--ink)}}
.ax{{font-size:11px;fill:var(--muted)}}.val{{font-size:12px;font-weight:600;fill:var(--ink)}}
.grid{{stroke:var(--line)}}.ci{{stroke:var(--ink);stroke-width:1.5}}table{{border-collapse:collapse;width:100%;
font-size:14px}}th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.03em}}
.num{{font-variant-numeric:tabular-nums}}.warn{{background:#fff4e5;border:1px solid #f3c98b;border-radius:10px;
padding:12px 16px;margin:0 0 20px}}.kf{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));
gap:14px}}.kf figure{{margin:0}}.kf .views{{display:flex;gap:4px}}.kf img{{width:50%;border-radius:6px;
border:1px solid var(--line)}}.kf figcaption{{font-size:13px;color:var(--muted);margin-top:6px}}
.kf b{{color:var(--ink)}}.dot{{display:inline-block;min-width:22px;padding:1px 6px;margin:1px;border-radius:5px;
font-size:12px;font-weight:600;text-align:center;text-decoration:none;color:#fff}}
.ok{{background:#2f8f5b}}.no{{background:#b9bec6}}.err{{background:#c4553f}}details{{margin:6px 0}}
summary{{cursor:pointer;color:var(--muted)}}pre{{white-space:pre-wrap;font:13px/1.5 ui-monospace,Menlo,monospace;
background:#f4f5f7;padding:10px 12px;border-radius:8px;margin:6px 0}}.legend span{{margin-right:14px}}
code{{font:13px ui-monospace,Menlo,monospace;background:#f1f2f4;padding:1px 5px;border-radius:4px}}
</style></head><body><main>"""
    body = [head]
    body.append(f"<h1>Do model-picked key frames help beyond retrying?</h1>"
                f"<p class='sub'>LIBERO-10 task {protocol.get('task_id')} &middot; model <code>{esc(protocol.get('model'))}"
                f"</code> &middot; {len(protocol.get('init_states', []))} initial states &middot; up to {attempts} "
                f"attempts in retry conditions &middot; started {esc(protocol.get('started'))}</p>")
    if fake:
        body.append("<div class='warn'><b>Dry run with a fake simulator.</b> These numbers come from a stand-in "
                    "that decides success at random. They check the pipeline and say nothing about the method.</div>")

    body.append("<h2>Success rates</h2><div class='grid2'>")
    body.append(f"<div class='card'>{bar_chart(st, 'first', 'First attempt succeeds')}</div>")
    body.append(f"<div class='card'>{bar_chart(st, 'any', f'Any attempt succeeds (up to {attempts})')}</div></div>")
    body.append("<p class='sub' style='margin-top:10px'>Bars show successes over initial states; whiskers are 95% "
                "Wilson intervals. Zero-shot and one-attempt conditions have only a first attempt.</p>")

    body.append("<div class='card'><table><tr><th>Condition</th><th>States</th><th>First attempt</th>"
                "<th>Any attempt</th><th>Mean attempts to success</th><th>Attempts run</th><th>Mean turns</th>"
                "<th>Outcomes</th></tr>")
    for c in [c for c in ORDER if c in st]:
        s = st[c]
        fl, fh = s["first_ci"]
        al, ah = s["any_ci"]
        outcomes = ", ".join(f"{k} {v}" for k, v in s["statuses"].items())
        body.append(f"<tr><td><b>{LABELS[c]}</b></td><td class='num'>{s['n']}</td>"
                    f"<td class='num'>{s['first']}/{s['n']} ({fl:.0%}&ndash;{fh:.0%})</td>"
                    f"<td class='num'>{s['any']}/{s['n']} ({al:.0%}&ndash;{ah:.0%})</td>"
                    f"<td class='num'>{s['mean_attempts_to_success'] or '&ndash;'}</td>"
                    f"<td class='num'>{s['attempts_run']}</td><td class='num'>{s['mean_turns']}</td>"
                    f"<td>{esc(outcomes)}</td></tr>")
    body.append("</table></div>")

    if key_pair:
        body.append("<h2>The comparison that isolates the key frames</h2><div class='card'>"
                    "<p style='margin-top:0'>Both conditions get the same number of attempts and the same lessons "
                    "between attempts, on the same initial states. The only difference is the key frames. Each "
                    "initial state is one pair.</p><table><tr><th></th><th>Any attempt</th><th>First attempt</th></tr>")
        for label, k in (("Both succeed", "both"), ("Only with key frames", "only_a"),
                         ("Only without key frames", "only_b"), ("Neither", "neither")):
            body.append(f"<tr><td>{label}</td><td class='num'>{key_pair[k]}</td>"
                        f"<td class='num'>{first_pair[k] if first_pair else '&ndash;'}</td></tr>")
        body.append(f"<tr><td><b>Exact McNemar p (two-sided)</b></td><td class='num'><b>{key_pair['p']:.3g}</b></td>"
                    f"<td class='num'>{first_pair['p']:.3g}</td></tr></table>"
                    "<p class='sub' style='margin:10px 0 0'>Only the states where exactly one condition succeeds "
                    "carry information about the difference. With few initial states the test has little power, so "
                    "read the counts first.</p></div>")

    if manifest:
        sel = manifest.get("selection", {})
        body.append(f"<h2>The key frames the model picked</h2><p class='sub'>From {sel.get('candidate_count')} "
                    f"candidates sampled evenly in time across demonstrations {esc(sel.get('demo_ids'))} of the "
                    f"official LIBERO-10 data. The model chose these and wrote the notes; nothing was hand-picked. "
                    f"Shown as the model sees them (rotated 180&deg;, as PEAR's cameras).</p><div class='kf'>")
        for f in manifest["frames"]:
            views = "".join(f"<img src='{embed(v['image'])}' alt='{esc(v.get('label'))} view of key frame'>"
                            for v in f["images"])
            body.append(f"<figure><div class='views'>{views}</div><figcaption><b>{esc(f['id'])} &middot; "
                        f"t = {f['seconds']:.1f} s</b><br>{esc(f['note'])}</figcaption></figure>")
        body.append("</div>")
        if manifest.get("success_criteria"):
            body.append(f"<div class='card' style='margin-top:14px'><b>Success criteria, in the model's words</b>"
                        f"<p style='margin:6px 0 0'>{esc(manifest['success_criteria'])}</p></div>")

    body.append("<h2>Every attempt</h2><p class='sub legend'><span><a class='dot ok'>1</a> success</span>"
                "<span><a class='dot no'>1</a> failure</span><span><a class='dot err'>1</a> error, parse failure or "
                "limit</span> &middot; the number is the attempt; click it for the video</p>"
                "<div class='card'><table><tr><th>Initial state</th>")
    conditions = [c for c in ORDER if c in grouped]
    body += [f"<th>{LABELS[c]}</th>" for c in conditions]
    body.append("</tr>")
    for state in sorted({s for g in grouped.values() for s in g}):
        body.append(f"<tr><td class='num'>{state}</td>")
        for c in conditions:
            cells = []
            for r in grouped[c].get(state, []):
                kind = "ok" if r.get("success") else ("no" if r.get("status") == "failure" else "err")
                href = f" href='{esc(r['video'])}'" if r.get("video") else ""
                cells.append(f"<a class='dot {kind}'{href} title='{esc(r.get('status'))}, {r.get('turns', 0)} turns'>"
                             f"{r.get('attempt', 1)}</a>")
            body.append(f"<td>{''.join(cells) or '&ndash;'}</td>")
        body.append("</tr>")
    body.append("</table></div>")

    lessons = [r for r in records if r.get("lesson")][:6]
    if lessons:
        body.append("<h2>What the model wrote between attempts</h2><p class='sub'>A sample of the notes carried into "
                    "the next attempt.</p>")
        for r in lessons:
            body.append(f"<details><summary>{LABELS[r['condition']]} &middot; initial state {r['init_state']} &middot; "
                        f"after attempt {r['attempt']}</summary><pre>{esc(r['lesson'])}</pre></details>")

    body.append("<h2>Protocol</h2><div class='card'><table>")
    for k in ("model", "base_url", "task_id", "init_states", "conditions", "attempts", "max_steps", "max_turns",
              "parse_retries", "temperature", "top_p", "prompt", "simulator"):
        body.append(f"<tr><td>{k}</td><td><code>{esc(protocol.get(k))}</code></td></tr>")
    body.append("</table><p class='sub' style='margin:10px 0 0'>The checkpoint was trained with RL on LIBERO, "
                "LIBERO-10 included, so its absolute success rates are not zero-shot generalization. All conditions "
                "use the same weights, so that exposure is held equal across them.</p></div></main></body></html>")
    path = folder / "report.html"
    path.write_text("".join(body))
    (folder / "summary.json").write_text(json.dumps(
        {"protocol": protocol, "stats": st, "paired_any": key_pair, "paired_first": first_pair}, indent=2))
    return path


if __name__ == "__main__":
    print(build_report(Path(sys.argv[1])))
