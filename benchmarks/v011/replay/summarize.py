"""Summarize the adjacent paired comparisons in samples.csv, using only the Python standard library."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
GOLD = "159499928c7f92b2c99b3fa4b2bb95d7bc554ed058d4ea1d410a44838eceb085"


def summary():
    groups = defaultdict(list)
    with (HERE / "samples.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            assert row["passed"] == row["cache_valid"] == "True"
            assert int(row["actual_prompt_tokens"]) == 98304
            if not row["case"].endswith("free"):
                assert row["output_sha256"] == GOLD
                assert row["tokens"] == row["forced"] == "2048"
            groups[row["case"], row["variant"]].append(row)
    print("|实验|臂|槽|tok/s 两轮|平均|窗数|每窗 ms|CPU ms|GPU 等待 ms|stage ms|draft ms|纯 MTP 接受|")
    print("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (case, arm), rows in groups.items():
        assert len(rows) == 2
        assert len({r["prompt_sha256"] for r in rows}) == 1
        assert len({r["spec"] for r in rows}) == 1

        def avg(key):
            return mean(float(r[key]) for r in rows)

        def net(key):
            return sum(int(r[key]) - int(r["suffix_" + key]) for r in rows)

        speeds = " / ".join(r["decode_tps"] for r in rows)
        print(f'|{case}|{arm}|{avg("slots"):g}|{speeds}|{avg("decode_tps"):.2f}|{avg("windows"):g}|'
              f'{avg("ms_window"):.3f}|{avg("cpu"):.3f}|{avg("reach"):.3f}|{avg("stage"):.3f}|'
              f'{avg("draft"):.3f}|{net("accepted")}/{net("offered")}|')


if __name__ == "__main__":
    summary()
