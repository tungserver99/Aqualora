"""Create protocol-ordered main and clean-control CSV tables from score files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from aqualora_sd21.audit import atomic_json
from aqualora_sd21.metrics import empirical_fpr, score_counts, threshold_for_fpr
from aqualora_sd21.protocol import MESSAGE_BITS, MODES, NULL_CONTROLS, POSITIVE_ROWS, STUDENTS, TARGET_FPRS

MAIN_FIELDS = ["method", "teacher_model", "student_model", "mode", "rank", "n_test", "mean_bit_accuracy",
               "native_target_tpr", "native_threshold_bits", "nominal_native_fpr", "tpr_at_nominal_1pct",
               "threshold_1pct_bits", "nominal_fpr_1pct", "empirical_fpr_native", "empirical_fpr_1pct",
               "n_null", "optimizer_steps", "stage1_optimizer_steps", "ppft_optimizer_steps",
               "total_optimizer_steps", "status", "provenance_checkpoint_hash"]
CONTROL_FIELDS = ["control", "n_null", "false_positives_native", "empirical_fpr_native", "nominal_fpr_native",
                  "false_positives_1pct", "empirical_fpr_1pct", "nominal_fpr_1pct", "status"]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def assemble(scores: Path, output: Path, steps: dict | None = None) -> dict:
    native_t, native_fpr = threshold_for_fpr(MESSAGE_BITS, TARGET_FPRS[0])
    one_t, one_fpr = threshold_for_fpr(MESSAGE_BITS, TARGET_FPRS[1])
    controls = {}
    for name in NULL_CONTROLS:
        path = scores / f"{name}.jsonl"
        if path.exists():
            controls[name] = read_jsonl(path)
    rows: list[dict] = []

    def add(label: str, model: str, mode: str, path: Path, null_name: str, rank: int | None = None) -> None:
        items = read_jsonl(path) if path.is_file() else []
        stats = score_counts([int(r["correct_bits"]) for r in items]) if items else {}
        null = controls.get(null_name, [])
        f_native = empirical_fpr((r["correct_bits"] for r in null), MESSAGE_BITS, native_t) if null else None
        f_one = empirical_fpr((r["correct_bits"] for r in null), MESSAGE_BITS, one_t) if null else None
        rows.append({"method": "AquaLoRA", "teacher_model": "Manojb/stable-diffusion-2-1-base",
                     "student_model": model, "mode": mode, "rank": rank, "n_test": len(items),
                     "mean_bit_accuracy": stats.get("mean_bit_accuracy"), "native_target_tpr": stats.get("tpr_native"),
                     "native_threshold_bits": native_t, "nominal_native_fpr": native_fpr,
                     "tpr_at_nominal_1pct": stats.get("tpr_0.01"), "threshold_1pct_bits": one_t,
                     "nominal_fpr_1pct": one_fpr, "empirical_fpr_native": None if f_native is None else f_native["empirical_fpr"],
                     "empirical_fpr_1pct": None if f_one is None else f_one["empirical_fpr"],
                     "n_null": len(null),
                     "optimizer_steps": ((steps or {}).get("teacher", {}).get("total", "") if label == "teacher"
                                        else (steps or {}).get(label, "")),
                     "stage1_optimizer_steps": (steps or {}).get("teacher", {}).get("stage1", "") if label == "teacher" else "",
                     "ppft_optimizer_steps": (steps or {}).get("teacher", {}).get("ppft", "") if label == "teacher" else "",
                     "total_optimizer_steps": (steps or {}).get("teacher", {}).get("total", "") if label == "teacher" else "",
                     "status": "complete" if len(items) == 1000 and len(null) == 1000 else ("pending" if not items else "incomplete"),
                     "provenance_checkpoint_hash": items[0].get("checkpoint_sha256", "") if items else ""})

    add("teacher", "SD2.1-base teacher", "teacher", scores / "teacher.jsonl", "teacher_sd21_clean")
    model_names = {"sd14": "SD1.4", "sana": "SANA-0.6B", "bksdm": "BK-SDM-Small", "janus": "Janus-Pro-1B"}
    for student in STUDENTS:
        for mode, rank in MODES:
            label = f"{student}_{mode}"
            add(label, model_names[student], mode, scores / f"{label}.jsonl", f"{student}_clean", rank)
    if len(rows) != POSITIVE_ROWS:
        raise AssertionError(f"expected {POSITIVE_ROWS} positive rows, got {len(rows)}")
    control_rows = []
    for control in NULL_CONTROLS:
        items = controls.get(control, [])
        native = empirical_fpr((r["correct_bits"] for r in items), MESSAGE_BITS, native_t) if items else None
        one = empirical_fpr((r["correct_bits"] for r in items), MESSAGE_BITS, one_t) if items else None
        control_rows.append({"control": control, "n_null": len(items),
                             "false_positives_native": None if native is None else native["false_positives"],
                             "empirical_fpr_native": None if native is None else native["empirical_fpr"],
                             "nominal_fpr_native": native_fpr,
                             "false_positives_1pct": None if one is None else one["false_positives"],
                             "empirical_fpr_1pct": None if one is None else one["empirical_fpr"],
                             "nominal_fpr_1pct": one_fpr,
                             "status": "complete" if len(items) == 1000 else "pending"})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary_long.csv", MAIN_FIELDS, rows)
    write_csv(output / "clean_controls.csv", CONTROL_FIELDS, control_rows)
    column_order = ["Teacher"] + [f"{model_names[s]} {m}" for s in STUDENTS for m, _ in MODES]
    for field, name in (("mean_bit_accuracy", "main_table_native_ba.csv"),
                        ("native_target_tpr", "main_table_native_tpr.csv"),
                        ("tpr_at_nominal_1pct", "main_table_tpr_1pct.csv")):
        values = {"Teacher" if r["mode"] == "teacher" else f"{r['student_model']} {r['mode']}": r[field] for r in rows}
        write_csv(output / name, ["metric", *column_order], [{"metric": field, **values}])
    summary = {"positive_rows": len(rows), "clean_controls": len(control_rows),
               "complete_positive_rows": sum(r["status"] == "complete" for r in rows),
               "complete_controls": sum(r["status"] == "complete" for r in control_rows),
               "overall_complete": all(r["status"] == "complete" for r in rows + control_rows)}
    atomic_json(output / "aggregation_status.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=Path("aqualora_sd21/work/results/scores"))
    parser.add_argument("--output", type=Path, default=Path("aqualora_sd21/work/results"))
    args = parser.parse_args()
    print(json.dumps(assemble(args.scores, args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
