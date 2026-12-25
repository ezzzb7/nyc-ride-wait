"""把 agg2_*.parquet 整理成研究用的半小时面板（研究分区 × 每 30 分钟一行）。

用法：python research/export_panel.py   （读 config.yaml，在 research/ 下输出 panel_30min.parquet / panel_30min.csv）
不做任何填补：没有有效等待样本的时段，等待列留空；夏令时不存在的两个时段保留为空行并标记 is_dst_gap=1。
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import yaml

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 相对路径均以 research/ 为准
CFG = yaml.safe_load(open("config.yaml", encoding="utf-8"))
sp = CFG["split"]
agg = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(CFG["data"]["agg_glob"]))])
agg = agg.groupby(["zone", "t"]).sum().reset_index()

TS = pd.date_range(sp["history_only"][0], pd.Timestamp(sp["exploratory_test"][1]) + pd.Timedelta("23:30:00"), freq="30min")
gap = (TS >= "2025-03-09 02:00") & (TS < "2025-03-09 03:00")
day = TS.normalize()
tr = (day >= sp["train"][0]) & (day <= sp["train"][1])
zmean = agg[agg.t.isin(TS[tr & ~gap])].groupby("zone").pu_trips.sum() / int((tr & ~gap).sum())
zones = sorted(zmean[zmean >= CFG["zones"]["min_mean_pu"]].index.astype(int))

idx = pd.MultiIndex.from_product([zones, TS], names=["zone_id", "slot_start"])
p = agg.rename(columns={"zone": "zone_id", "t": "slot_start"}).set_index(["zone_id", "slot_start"]).reindex(idx)
count_cols = ["pu_trips", "pu_wait_n", "pu_wait_gt10", "req_trips", "req_wait_n", "req_wait_gt10", "req_wait_gt15", "arr_trips"]
p[count_cols] = p[count_cols].fillna(0)
p[["pu_wait_sum", "req_wait_sum"]] = p[["pu_wait_sum", "req_wait_sum"]].fillna(0.0)
p = p.reset_index()
g = np.tile(gap, len(zones))
p.loc[g, count_cols + ["pu_wait_sum", "req_wait_sum"]] = np.nan
p["is_dst_gap"] = g.astype(int)

with np.errstate(invalid="ignore", divide="ignore"):
    p["req_wait_mean_min"] = np.where(p.req_wait_n >= 1, p.req_wait_sum / p.req_wait_n / 60, np.nan)
    p["pu_wait_mean_min"] = np.where(p.pu_wait_n >= 1, p.pu_wait_sum / p.pu_wait_n / 60, np.nan)
p["wait_target_valid"] = (p.req_wait_n >= CFG["targets"]["wait"]["min_trips"]).astype(int)

lab = np.select([np.tile(day >= sp[k][0], 1) & np.tile(day <= sp[k][1], 1) for k in
                 ["history_only", "train", "validation", "exploratory_test"]],
                ["history_only", "train", "validation", "exploratory_test"], "")
p["split"] = np.tile(lab, len(zones))
lk = pd.read_csv(CFG["data"]["zone_lookup"]).set_index("LocationID")
p["borough"] = lk.loc[p.zone_id, "Borough"].values
p["zone_name"] = lk.loc[p.zone_id, "Zone"].values
p["slot_start"] = p.slot_start.dt.strftime("%Y-%m-%d %H:%M")

cols = ["slot_start", "zone_id", "zone_name", "borough", "split", "is_dst_gap",
        "pu_trips", "arr_trips", "req_trips",
        "req_wait_n", "req_wait_sum", "req_wait_mean_min", "req_wait_gt10", "req_wait_gt15", "wait_target_valid",
        "pu_wait_n", "pu_wait_sum", "pu_wait_mean_min", "pu_wait_gt10"]
p = p[cols]
for c in ["req_wait_sum", "pu_wait_sum", "req_wait_mean_min", "pu_wait_mean_min"]:
    p[c] = p[c].round(3)
p.to_parquet("panel_30min.parquet", index=False)
p.to_csv("panel_30min.csv", index=False, encoding="utf-8-sig")
s = dict(zones=len(zones), slots=len(TS), dst_gap_slots=int(gap.sum()), rows=len(p),
         rows_by_split=p[p.is_dst_gap == 0].groupby("split").size().to_dict(),
         wait_target_valid_by_split=p[p.is_dst_gap == 0].groupby("split").wait_target_valid.sum().to_dict(),
         wait_target_missing_by_split=(p[p.is_dst_gap == 0].groupby("split").wait_target_valid.apply(lambda x: int((x == 0).sum()))).to_dict())
json.dump(s, open("panel_summary.json", "w"), indent=1)
print(json.dumps(s, indent=1))
