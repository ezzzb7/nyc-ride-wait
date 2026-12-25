"""由 2025 年 7 月的分区汇总表生成在线服务使用的历史数组 data/history_2025-07.npz。

输入：data/agg/agg2_2025-07.parquet（research/nyc_aggregate.py 的输出）、online/zones.json（235 个研究分区）
输出：data/history_2025-07.npz，两个 235 × 1488 的数组（7 月每 30 分钟一列）：
  pickup —— 上车行程量（按上车时段）
  wait   —— 请求至上车的平均等待（分钟，按请求时段，保留两位小数）；有效样本少于 5 条的时段为 NaN

用法：python scripts/build_history.py   （download_data.py 会自动调用）
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "data" / "agg" / "agg2_2025-07.parquet"
OUT = ROOT / "data" / "history_2025-07.npz"
MIN_WAIT_TRIPS = 5


def main():
    ids = [z["id"] for z in json.loads((ROOT / "online" / "zones.json").read_text(encoding="utf-8"))]
    slots = pd.date_range("2025-07-01", "2025-07-31 23:30", freq="30min")
    a = pd.read_parquet(AGG, columns=["zone", "t", "pu_trips", "req_wait_n", "req_wait_sum"])
    grid = lambda col: (a.pivot_table(index="zone", columns="t", values=col, aggfunc="sum")
                        .reindex(index=ids, columns=slots).fillna(0).to_numpy(float))
    pickup, n, s = grid("pu_trips"), grid("req_wait_n"), grid("req_wait_sum")
    with np.errstate(invalid="ignore", divide="ignore"):
        wait = np.where(n >= MIN_WAIT_TRIPS, np.round(s / n / 60, 2), np.nan)
    np.savez_compressed(OUT, pickup=pickup, wait=wait)
    print(f"{OUT.relative_to(ROOT)}: {pickup.shape[0]} zones x {pickup.shape[1]} slots, "
          f"{int(np.isfinite(wait).sum()):,} valid wait values")


if __name__ == "__main__":
    main()
