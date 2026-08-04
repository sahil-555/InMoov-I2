"""Evaluation: full closed-loop system vs the 3 proposal baselines + robustness sweeps.

Runs every system over one labelled scene set, scores grasp decisions (vs the analytic
ground truth) and end-to-end performance, sweeps robustness on the full system, and
writes a JSON + Markdown report.

    python scripts/eval.py --n 80
    python scripts/eval.py --smoke
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inmoov_grasp.eval.baselines import build_systems  # noqa: E402
from inmoov_grasp.eval.metrics import summarize  # noqa: E402
from inmoov_grasp.eval.robustness import run_all  # noqa: E402
from inmoov_grasp.grasp.analytic import load_feasibility  # noqa: E402
from inmoov_grasp.pipeline.run import sample_scene_params  # noqa: E402

SYS_ORDER = ("full", "scripted", "detect_only", "pose_no_feedback")


def _row(name: str, s: dict) -> str:
    d, e = s["decision"], s["endtoend"]
    return (f"| {name} | {d['accuracy']:.2f} | {d['f1']:.2f} | "
            f"{e['success_rate_on_graspable']:.2f} | {e['detection_rate']:.2f} | "
            f"{e['mean_retries']:.2f} | {e['contact_cutoff_rate']:.2f} | "
            f"{e['mean_latency_ms']:.0f} |")


def _robust_table(title: str, rows: list[dict]) -> str:
    head = (f"\n**{title}**\n\n| level | n | success@graspable | detection | "
            "decision_acc |\n|---|---|---|---|---|\n")
    body = "".join(
        f"| {r['level']} | {r['n']} | {r['success_rate_on_graspable']:.2f} | "
        f"{r['detection_rate']:.2f} | {r['decision_accuracy']:.2f} |\n" for r in rows)
    return head + body


def build_report(summaries: dict, robustness: dict, n: int, seed: int) -> str:
    lines = [
        "# InMoov i2 — Autonomous Grasping Evaluation",
        "",
        f"Scenes: {n} (seed {seed}); sim is the ground-truth source (analytic grasp "
        "feasibility = label). Grasp *decision* metrics score graspable-vs-not against "
        "that label; end-to-end success is over truly-graspable objects.",
        "",
        "## Systems vs baselines",
        "",
        "| system | decision_acc | decision_F1 | success@graspable | detection_rate | "
        "mean_retries | contact_cutoff | latency_ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in SYS_ORDER:
        if name in summaries:
            lines.append(_row(name, summaries[name]))
    lines += [
        "",
        "Reading it: the **full** closed-loop system should lead on decision quality "
        "(it filters by learned + analytic feasibility) while using the **contact "
        "cutoff** (non-zero `contact_cutoff`). `scripted` (no perception) and "
        "`detect_only` (no reasoning) make worse grasp/no-grasp decisions; "
        "`pose_no_feedback` matches the full system's decisions but never stops on "
        "contact (`contact_cutoff = 0`), the safety gap closed-loop control fills.",
    ]
    if robustness:
        lines.append("\n## Robustness (full system)")
        lines.append(_robust_table("Object size (×base)", robustness["size"]))
        lines.append(_robust_table("Reach / lateral offset (m)", robustness["reach"]))
        lines.append(_robust_table("Depth sensor noise (m)", robustness["noise"]))
        lines.append(_robust_table("Clutter (# distractors)", robustness["clutter"]))
    lines += [
        "",
        "## Notes / honest limitations",
        "- The bare hand model has limited finger reach, so the full dynamic "
        "close/lift/shake grasp is the documented Phase-2 physics upgrade; success "
        "here follows the proposal's analytic in-sim criterion, with MuJoCo "
        "finger/object contacts logged as a diagnostic.",
        "- Perception runs on MuJoCo ground-truth segmentation + metric depth; the "
        "learned YOLO/SAM2/Depth-Anything and NIM open-vocab paths are weight/key-gated "
        "and swap in unchanged on hardware.",
        "- Hardware bring-up (Phase 7) is gated on the physical arm.",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-robustness", action="store_true")
    a = ap.parse_args()

    n = 6 if a.smoke else a.n
    scenes = sample_scene_params(n, seed=a.seed)
    feas = load_feasibility()
    print(f"[eval] feasibility model: {'loaded' if feas else 'analytic-only'}; "
          f"{n} scenes")

    systems = build_systems(feas)
    summaries, raw = {}, {}
    for name in SYS_ORDER:
        results = systems[name].run_many(scenes)
        summaries[name] = summarize(results)
        raw[name] = [r.to_dict() for r in results]
        e = summaries[name]["endtoend"]
        d = summaries[name]["decision"]
        print(f"  {name:16s} dec_acc={d['accuracy']:.2f} "
              f"succ@graspable={e['success_rate_on_graspable']:.2f} "
              f"cutoff={e['contact_cutoff_rate']:.2f}")

    robustness = {}
    if not a.no_robustness:
        rb_scenes = scenes[:min(len(scenes), 6 if a.smoke else 12)]
        robustness = run_all(systems["full"], rb_scenes)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_results.json").write_text(
        json.dumps({"n": n, "seed": a.seed, "summaries": summaries,
                    "robustness": robustness}, indent=2), encoding="utf-8")
    report = build_report(summaries, robustness, n, a.seed)
    (out / "eval_report.md").write_text(report, encoding="utf-8")
    print(f"[eval] wrote {out/'eval_report.md'} and {out/'eval_results.json'}")
    print("EVAL_OK")


if __name__ == "__main__":
    main()
