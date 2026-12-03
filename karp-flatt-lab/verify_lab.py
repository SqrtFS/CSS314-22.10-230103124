import json
import sys

MIN_SECONDS = 7000
EXPECTED = {"task1": 21, "task2": 12, "task3": 12, "task4": 10}


def main():
    errors, trials = [], {}
    for task, count in EXPECTED.items():
        try:
            with open(f"logs/{task}.jsonl") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        except (OSError, ValueError) as exc:
            errors.append(f"{task}: {exc}")
            continue
        trials[task] = [r for r in rows if r.get("type") == "trial"]
        if len(trials[task]) != count:
            errors.append(f"{task}: {len(trials[task])} trials, expected {count}")
        base = {r["sha256"] for r in trials[task] if r["p"] == 1}
        if len(base) != 1:
            errors.append(f"{task}: p=1 hash missing or inconsistent")
        elif any(r["sha256"] not in base for r in trials[task]):
            errors.append(f"{task}: a multi-worker hash differs from the p=1 baseline")
    if trials.get("task2") and trials.get("task3"):
        if {r["sha256"] for r in trials["task2"]} != {r["sha256"] for r in trials["task3"]}:
            errors.append("task2 and task3 final grids differ")
        else:
            print("Task 2 / Task 3 grid hash: MATCH")

    total = sum(r["T_p"] for rows in trials.values() for r in rows)
    print(f"Total trial time: {total:.1f} s ({total / 60:.1f} min), required {MIN_SECONDS} s")
    if total < MIN_SECONDS:
        errors.append("total trial time is below the required minimum")

    line = "+-------+----------+---+----------+----------+-------+-------+---------+"
    print(line)
    print("| task  | mode     | p |   T1 (s) |   Tp (s) |  S(p) |  E(p) |    e(p) |")
    print(line)
    for task, rows in trials.items():
        base = [r["T_p"] for r in rows if r["p"] == 1]
        if not base:
            continue
        t1 = sum(base) / len(base)
        keys = list(dict.fromkeys((r["mode"], r["p"]) for r in rows))
        for mode, p in keys:
            group = [r["T_p"] for r in rows if (r["mode"], r["p"]) == (mode, p)]
            tp = sum(group) / len(group)
            s = t1 / tp
            e = "-" if p == 1 else f"{(1 / s - 1 / p) / (1 - 1 / p):.4f}"
            print(f"| {task} | {mode:8} | {p} | {t1:8.2f} | {tp:8.2f} | "
                  f"{s:5.2f} | {s / p:5.2f} | {e:>7} |")
        print(line)

    for error in errors:
        print("ERROR:", error)
    print("RESULT:", "FAIL" if errors else "PASS")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
