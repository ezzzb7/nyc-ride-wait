"""NYC TLC 高容量网约车（HVFHV）逐单记录 → 分区 × 30 分钟汇总（v2）。

用法：python research/nyc_aggregate.py 2025-01 2025-02 ...
输入：data/raw/fhvhv_tripdata_<月>.parquet；输出：data/agg/agg2_<月>.parquet、data/agg/dq2_<月>.json。原始文件不改动。

时间均为纽约当地时间（数据原样，无时区标记）。所有统计只覆盖“已记录的完成行程”，
数据中没有取消或未应答的请求，也没有实时空闲车辆信息。

三种时间口径（字段前缀说明它按哪个时间汇总）：
  req_*  按请求时间 request_datetime 所在时段、上车分区 PULocationID 汇总  —— 用作“等待时长”预测目标
  pu_*   按上车时间 pickup_datetime 所在时段、上车分区汇总                 —— 上车行程量目标；以及可在时段结束时观测到的等待特征
  arr_*  按下车时间 dropoff_datetime 所在时段、下车分区 DOLocationID 汇总  —— 到达行程量（候选运力相关特征，不是可用车辆数）

等待时长 wait = pickup_datetime − request_datetime（秒）。只有 0 ≤ wait ≤ 7200 计入；其余计入质量记录。
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

COLS = ["request_datetime", "pickup_datetime", "dropoff_datetime", "PULocationID", "DOLocationID"]
SLOT = "30min"
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
AGG = os.path.join(HERE, "..", "data", "agg")


def run_month(m: str) -> None:
    t0 = time.time()
    f = pq.ParquetFile(os.path.join(RAW, f"fhvhv_tripdata_{m}.parquet"))
    ms = pd.Timestamp(m + "-01")
    me = ms + pd.offsets.MonthBegin(1)
    dq = dict(month=m, rows=0, null_request=0, null_pickup=0, null_dropoff=0, pu_zone_invalid=0, do_zone_invalid=0,
              wait_negative=0, wait_over_2h=0, request_outside_month=0, pickup_outside_month=0,
              dropoff_outside_month=0, dst_gap_records=0)
    R, P, A = [], [], []
    for b in f.iter_batches(batch_size=1_000_000, columns=COLS):
        d = b.to_pandas()
        n = len(d)
        dq["rows"] += n
        dq["null_request"] += int(d.request_datetime.isna().sum())
        dq["null_pickup"] += int(d.pickup_datetime.isna().sum())
        dq["null_dropoff"] += int(d.dropoff_datetime.isna().sum())
        puv = d.PULocationID.between(1, 263)
        dov = d.DOLocationID.between(1, 263)
        dq["pu_zone_invalid"] += int((~puv).sum())
        dq["do_zone_invalid"] += int((~dov).sum())
        # 2025-03-09 02:00–02:59 本地时间不存在（夏令时）
        for c in ("request_datetime", "pickup_datetime", "dropoff_datetime"):
            t = d[c]
            dq["dst_gap_records"] += int(((t >= "2025-03-09 02:00") & (t < "2025-03-09 03:00")).sum())
        w = (d.pickup_datetime - d.request_datetime).dt.total_seconds()
        ok = w.between(0, 7200)
        dq["wait_negative"] += int((w < 0).sum())
        dq["wait_over_2h"] += int((w > 7200).sum())
        wv = w.where(ok)
        flags = pd.DataFrame({"wait": wv, "ok": ok.astype(np.int32),
                              "gt10": ((w > 600) & ok).astype(np.int32),
                              "gt15": ((w > 900) & ok).astype(np.int32)})

        # 按请求时段
        rin = d.request_datetime.between(ms, me, inclusive="left")
        dq["request_outside_month"] += int((~rin & d.request_datetime.notna()).sum())
        sel = rin & puv
        g = pd.concat([d.loc[sel, ["PULocationID"]], flags[sel]], axis=1)
        g["t"] = d.loc[sel, "request_datetime"].dt.floor(SLOT)
        R.append(g.groupby(["PULocationID", "t"]).agg(req_trips=("ok", "size"), req_wait_n=("ok", "sum"),
                                                       req_wait_sum=("wait", "sum"), req_wait_gt10=("gt10", "sum"),
                                                       req_wait_gt15=("gt15", "sum")))
        # 按上车时段
        pin = d.pickup_datetime.between(ms, me, inclusive="left")
        dq["pickup_outside_month"] += int((~pin & d.pickup_datetime.notna()).sum())
        sel = pin & puv
        g = pd.concat([d.loc[sel, ["PULocationID"]], flags[sel]], axis=1)
        g["t"] = d.loc[sel, "pickup_datetime"].dt.floor(SLOT)
        P.append(g.groupby(["PULocationID", "t"]).agg(pu_trips=("ok", "size"), pu_wait_n=("ok", "sum"),
                                                       pu_wait_sum=("wait", "sum"), pu_wait_gt10=("gt10", "sum")))
        # 按下车时段（到达）
        ain = d.dropoff_datetime.between(ms, me, inclusive="left")
        dq["dropoff_outside_month"] += int((~ain & d.dropoff_datetime.notna()).sum())
        sel = ain & dov
        A.append(d.loc[sel].groupby([d.loc[sel, "DOLocationID"].rename("PULocationID"),
                                     d.loc[sel, "dropoff_datetime"].dt.floor(SLOT).rename("t")]).size()
                 .rename("arr_trips"))
        print(f"  {m}: {dq['rows']:,} rows, {time.time() - t0:.0f}s", flush=True)

    req = pd.concat(R).groupby(level=[0, 1]).sum()
    pu = pd.concat(P).groupby(level=[0, 1]).sum()
    arr = pd.concat(A).groupby(level=[0, 1]).sum()
    agg = pu.join(req, how="outer").join(arr, how="outer").reset_index().rename(columns={"PULocationID": "zone"})
    for c in agg.columns:
        if c in ("zone", "t", "req_wait_sum", "pu_wait_sum"):
            continue
        agg[c] = agg[c].fillna(0).astype(np.int32)
    for c in ("req_wait_sum", "pu_wait_sum"):
        agg[c] = agg[c].fillna(0.0)
    agg["zone"] = agg["zone"].astype(np.int16)
    os.makedirs(AGG, exist_ok=True)
    agg.to_parquet(os.path.join(AGG, f"agg2_{m}.parquet"), index=False)
    dq["agg_rows"] = len(agg)
    dq["seconds"] = round(time.time() - t0, 1)
    json.dump(dq, open(os.path.join(AGG, f"dq2_{m}.json"), "w"), indent=1)
    print(json.dumps(dq), flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run_month(m)
