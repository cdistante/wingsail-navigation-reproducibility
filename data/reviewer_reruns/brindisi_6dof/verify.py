"""Recompute protected-departure results from paired Brindisi records."""

import csv
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    arms = load("matched_arms.csv")
    cases = load("matched_cases.csv")
    for forcing, expected in (
        ("october-full", (12, 6, 20, 28, 2, 0)),
        ("november-full", (12, 12, 28, 28, 0, 0)),
    ):
        rows = [row for row in cases if row["method"] == "departure" and row["forcing"] == forcing]
        selected = [row for row in arms if row["method"] == "departure" and row["forcing"] == forcing]
        require(len(selected) == 1, f"{forcing}: expected one protected-departure arm")
        require(len({row["case"] for row in rows}) == len(rows), f"{forcing}: repeated case")
        result = (
            len(rows),
            sum(row["6dof_completed"] == "True" for row in rows),
            sum(int(row["6dof_captured"]) for row in rows),
            sum(int(row["expected"]) for row in rows),
            sum(int(row["6dof_applied_controls"]) == 0 for row in rows),
            sum(int(row["6dof_budget_overruns"]) for row in rows),
        )
        columns = (
            "missions", "6dof_completed", "6dof_captured", "expected",
            "6dof_no_applied_motion", "6dof_budget_overruns",
        )
        require(result == expected == tuple(int(selected[0][key]) for key in columns),
                f"{forcing}: count mismatch")
        sailing = [row for row in rows if int(row["6dof_applied_controls"]) > 0]
        minima = []
        for key in ("6dof_truth_full_reserve_m", "6dof_report_full_reserve_m"):
            limit = min(float(row[key]) for row in sailing)
            require(limit > 0 and isclose(limit, float(selected[0][key]), abs_tol=1e-9),
                    f"{forcing}: {key} mismatch")
            minima.append(limit)
        print(f"{forcing}: {result[1]}/{result[0]} completed, {result[2]}/{result[3]} captures, "
              f"{result[4]} with no motion, full margins {minima[0]:+.3f}/{minima[1]:+.3f} m")


if __name__ == "__main__":
    main()
