"""Check the published AutoMine aggregates and print Supplementary Table S6."""
from pathlib import Path
import csv

root = Path(__file__).resolve().parent


def read(filename):
    with (root / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def percentage(count, total):
    return f"{100 * int(count) / int(total):.2f}"


def main():
    rows = read("group_metrics.csv")
    records = {(r["group"], r["tracker"], r["method"]): r for r in rows}
    assert len(records) == len(rows)
    coverage = read("automine_coverage.csv")
    assert len(records) == 3 * len(coverage)
    headers = ("annotated", "matched_all", "unobservable", "scored", "raw_bad",
               "raw_correct", "sequences", "scans", "scored_sequences", "sequence_local_trucks")
    groups = {"new_03_10": range(3, 11), "previous_01_02": range(1, 3),
              "all_01_10": range(1, 11)}
    print("Scenes | Tracker | Targets | Matched | Scored | Opposed | MAE | R/H | Complete")
    for c in coverage:
        g, t = c["group"], c["tracker"]
        arms = [records[g, t, m] for m in ("raw", "speed", "full")]
        for r in arms:
            assert all(c[k] == r[k] for k in headers)
            assert int(r["matched_all"]) == int(r["scored"]) + int(r["unobservable"])
            assert int(r["scored"]) == int(r["raw_bad"]) + int(r["raw_correct"])
            assert int(r["net"]) == int(r["repairs"]) - int(r["harms"])
            assert int(r["complete"]) <= int(r["episodes"])
            if g in groups:
                for k in (*headers, "episodes", "complete", "repairs", "harms", "net", "persistent_harms"):
                    assert int(r[k]) == sum(int(records[f"scene_{i:02d}", t, r["method"]][k])
                                            for i in groups[g]), (g, t, k)
        for k in ("matched_all", "scored"):
            assert c[k + "_pct"] == percentage(c[k], c["annotated"])
        if g not in groups:
            continue
        if g == "new_03_10":
            full = arms[-1]
            count = 5 if t == 'AB3DMOT' else 3
            assert int(full["episodes"]) == 0 and int(full["net"]) == -7
            assert int(full["persistent_harms"]) == 1
            assert int(full["longest_harm_frames"]) == count
            assert int(records["scene_03", t, "full"]["longest_harm_frames"]) == count
        mae = " / ".join(f"{float(r['mae_deg']):.2f}" for r in arms)
        rh = ", ".join(r["repairs"] + "/" + r["harms"] for r in arms[1:])
        complete = ", ".join(r["complete"] + "/" + r["episodes"] for r in arms[1:])
        print(g, t, c["annotated"], *(f"{c[k]} ({c[k + '_pct']}%)" for k in ("matched_all", "scored")),
              c["raw_bad"], mae, rh, complete if int(arms[0]["episodes"]) else "—", sep=" | ")


if __name__ == "__main__":
    main()
