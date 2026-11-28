#!/usr/bin/env python3
"""Verify the published Otranto 6-DOF case and capture records."""

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORDER = (
    ("outbound", "002"), ("outbound", "003"), ("outbound", "004"),
    ("outbound", "005"), ("return", "004"), ("return", "003"),
    ("return", "002"), ("return", "001"),
)


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise SystemExit(f"Verification failed: {message}")


def summarize(pairs, audits, captures, workers, prefix):
    minima_truth, minima_report, max_decision = [], [], []
    attempts = overruns = dropout_peaks = 0
    for pair in pairs:
        case = pair["case"]
        audit = audits[case, workers]
        events = sorted(captures[case], key=lambda row: int(row["capture_index"]))
        require(
            [(r["phase"], r["waypoint"]) for r in events] == list(ORDER)
            and [int(r["capture_index"]) for r in events] == list(range(1, 9))
            and pair[prefix + "capture_order"] == " → ".join(" ".join(mark) for mark in ORDER)
            and int(pair[prefix + "captures"]) == len(events) == 8,
            f"{case}, {workers} workers: capture order or count",
        )
        steps = [int(r["step"]) for r in events]
        distances = [float(r[f"distance_{workers}_workers_m"]) for r in events]
        require(
            0 < steps[0] and all(a < b for a, b in zip(steps, steps[1:]))
            and all(0 <= d <= 50 for d in distances),
            f"{case}, {workers} workers: capture step or distance",
        )
        require(
            pair[prefix + "mission_status"] == "completed"
            and int(pair[prefix + "parallel_jobs"]) == workers
            and audit["prediction_model"] == "fossen_3dof"
            and audit["plant_model"] == "fossen_6dof"
            and float(audit["integration_substep_s"]) == 0.05,
            f"{case}, {workers} workers: status or run configuration",
        )
        count = int(pair[prefix + "decision_attempts"])
        peak = float(pair[prefix + "max_decision_s"])
        late = int(pair[prefix + "decisions_at_or_above_5s"])
        require(
            count == steps[-1] and float(pair[prefix + "sailing_seconds"]) == 5 * count
            and 0 < peak < 5 and late == 0,
            f"{case}, {workers} workers: decision count, sailing duration or deadline",
        )
        attempts += count
        max_decision.append(peak)
        overruns += late
        dropout_peaks += pair[prefix + "both_65_s_ais_dropouts"] == "True"
        reserve = float(audit["steering_reserve_m"])
        require(reserve == 3, f"{case}: steering reserve")
        for mode, minima in (("truth", minima_truth), ("report", minima_report)):
            margin = float(pair[prefix + mode + "_margin_m"])
            require(
                margin > 0
                and int(audit[f"{mode}_actions_inside_with_reserve"]) == 0
                and math.isclose(
                    float(audit[f"{mode}_full_before_reserve_m"]) - reserve,
                    margin, rel_tol=0, abs_tol=1e-9
                ),
                f"{case}, {workers} workers: {mode} reserve-inclusive clearance",
            )
            minima.append(margin)
        require(
            all(re.fullmatch(r"[a-f0-9]{64}", audit[k]) for k in (
                "original_summary_sha256", "original_clearance_sha256",
                "original_decisions_sha256"
            )),
            f"{case}, {workers} workers: original audit digest format",
        )
    return len(pairs), len(pairs) * len(ORDER), attempts, overruns, max(max_decision), min(minima_truth), min(minima_report), dropout_peaks


def main():
    pairs = rows("paired_parallel_deadline.csv")
    case_names = {row["case"] for row in pairs}
    require(
        len(pairs) == len(case_names) == 36
        and Counter(name.split("/", 1)[0] for name in case_names)
        == {"monthly": 6, "lookout": 6, "drift": 4, "week_full": 20},
        "36 unique cases in the four recorded suites",
    )
    capture_rows = rows("captures.csv")
    captures = defaultdict(list)
    for row in capture_rows:
        captures[row["case"]].append(row)
        require(
            row["distance_6_workers_m"] == row["distance_8_workers_m"],
            f"{row['case']}: matched capture distances",
        )
    require(len(capture_rows) == 288 and set(captures) == case_names, "capture roster")
    audit_rows = rows("case_audit.csv")
    audits = {(row["case"], int(row["workers"])): row for row in audit_rows}
    require(
        len(audit_rows) == len(audits) == 72
        and set(audits) == {(case, worker_count) for case in case_names for worker_count in (6, 8)},
        "audit roster",
    )
    for row in pairs:
        require(
            all(row[field] == "True" for field in (
                "same_replay_fields", "same_order_and_capture_values", "clearance_preserved"
            ))
            and all(row["before_" + field] == row["after_" + field] for field in (
                "sailing_seconds", "truth_margin_m", "report_margin_m", "decision_attempts"
            )),
            f"{row['case']}: recorded paired invariants",
        )
    for workers, prefix, expected_peak in ((6, "before_", "2.809"), (8, "after_", "3.058")):
        missions, gates, attempts, late, peak, truth, report, dropouts = summarize(
            pairs, audits, captures, workers, prefix
        )
        require(
            (missions, gates, attempts, late, dropouts) == (36, 288, 164112, 0, 35)
            and f"{peak:.3f}" == expected_peak
            and f"{truth:.3f}" == "27.048" and f"{report:.3f}" == "42.283",
            f"{workers} workers: headline values",
        )
        print(f"{workers} workers: {missions}/36 completed, {gates}/288 ordered captures within 50 m")
        print(f"  {attempts:,} decisions, {late} at or above 5 s, peak {peak:.3f} s")
        print(f"  Full minimum margins with reserve: truth {truth:+.3f} m, reports {report:+.3f} m")
        print(f"  Both underway 65 s AIS report-age peaks: {dropouts}/36 cases")
    print("Recorded Otranto 6-DOF results verified.")


if __name__ == "__main__":
    main()
