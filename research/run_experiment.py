"""区域上车行程量与等待时长短时预测、长等待预警实验。

用法：
    python research/run_experiment.py        # 开发模式：训练 → 验证选参/选阈值 → 探索性测试（6 月）
    python research/run_experiment.py --final # 最终测试（7 月），只在目标值与阈值冻结后运行一次
所有日期、阈值规则、模型候选见 config.yaml。输出写到 research/outputs/（或 research/outputs_final/）。
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

FINAL = "--final" in sys.argv
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 相对路径均以 research/ 为准
IMP = {}
CFG = yaml.safe_load(open(os.environ.get("CFG", "config.yaml"), encoding="utf-8"))
OUT = os.environ.get("OUT") or ("outputs_final" if FINAL else "outputs")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- 1. 面板
files = sorted(glob.glob(CFG["data"]["agg_glob"]))
if FINAL:
    files += sorted(glob.glob(CFG["data"]["final_agg_glob"]))
agg = pd.concat([pd.read_parquet(f) for f in files]).groupby(["zone", "t"]).sum().reset_index()
sp = CFG["split"]
end = CFG["final_test"]["period"][1] if FINAL else sp["exploratory_test"][1]
TS = pd.date_range(sp["history_only"][0], pd.Timestamp(end) + pd.Timedelta("23:30:00"), freq="30min")
dst_gap = (TS >= "2025-03-09 02:00") & (TS < "2025-03-09 03:00")
day = TS.normalize()


def period_mask(p):
    return (day >= pd.Timestamp(p[0])) & (day <= pd.Timestamp(p[1]))


M_TRAIN, M_VAL, M_TEST = period_mask(sp["train"]), period_mask(sp["validation"]), period_mask(sp["exploratory_test"])
M_FINAL = period_mask(CFG["final_test"]["period"]) if FINAL else np.zeros(len(TS), bool)

# 研究分区：只用训练期选
tr_days = (agg.t >= sp["train"][0]) & (agg.t < pd.Timestamp(sp["train"][1]) + pd.Timedelta("1D"))
n_train_slots = int((M_TRAIN & ~dst_gap).sum())
zmean = agg[tr_days].groupby("zone").pu_trips.sum() / n_train_slots
ZONES = np.array(sorted(zmean[zmean >= CFG["zones"]["min_mean_pu"]].index.astype(int)))
Z, T = len(ZONES), len(TS)
zi = {z: i for i, z in enumerate(ZONES)}
log("zones", Z, "slots", T)

a = agg[agg.zone.isin(ZONES) & agg.t.isin(TS)]
ri = a.zone.map(zi).values
ci = pd.Index(TS).get_indexer(a.t)


def grid(col, fill=0.0):
    g = np.full((Z, T), fill, dtype=np.float64)
    g[ri, ci] = a[col].values
    g[:, dst_gap] = np.nan
    return g


G = {c: grid(c) for c in ["pu_trips", "arr_trips", "req_trips", "req_wait_n", "req_wait_sum", "req_wait_gt10",
                          "pu_wait_n", "pu_wait_sum", "pu_wait_gt10"]}
MIN_N = CFG["targets"]["wait"]["min_trips"]
with np.errstate(invalid="ignore", divide="ignore"):
    WAIT = np.where(G["req_wait_n"] >= MIN_N, G["req_wait_sum"] / G["req_wait_n"] / 60, np.nan)      # 目标：按请求时段
    PUW = np.where(G["pu_wait_n"] >= 3, G["pu_wait_sum"] / G["pu_wait_n"] / 60, np.nan)            # 特征：按上车时段（可观测）
    PUG10 = np.where(G["pu_wait_n"] >= 3, G["pu_wait_gt10"] / G["pu_wait_n"], np.nan)
    RQW_ALL = np.where(G["req_wait_n"] >= 1, G["req_wait_sum"] / G["req_wait_n"] / 60, np.nan)    # 仅用于 ≥24h 前的滞后
PU, ARR = G["pu_trips"], G["arr_trips"]
LRATIO = np.log((PU + 1) / (ARR + 1))

# 训练期基线：分区 × 星期 × 时段均值；长等待阈值：分区训练期第 90 百分位
dow, slot = TS.dayofweek.values, (TS.hour * 2 + TS.minute // 30).values
key = dow * 48 + slot


def ha(arr):
    out = np.full((Z, 7 * 48), np.nan)
    m = M_TRAIN & ~dst_gap
    for k in range(7 * 48):
        sel = m & (key == k)
        with np.errstate(all="ignore"):
            out[:, k] = np.nanmean(arr[:, sel], axis=1)
    return out[:, key]


HA_PU, HA_W = ha(PU), ha(WAIT)
TAU = np.nanquantile(np.where(M_TRAIN, WAIT, np.nan), CFG["long_wait"]["quantile"], axis=1)
LONG = np.where(np.isnan(WAIT), np.nan, (WAIT >= TAU[:, None]).astype(float))

# 外部数据
W = pd.DataFrame(json.load(open(CFG["data"]["weather"]))["hourly"])
W["time"] = pd.to_datetime(W.time)
W = W.set_index("time").reindex(pd.date_range(TS[0].floor("h"), TS[-1].floor("h"), freq="h")).ffill()
WX = {c: W[c].reindex(TS.floor("h")).values for c in ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m"]}
HOL = pd.to_datetime(["2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26", "2025-06-19", "2025-07-04"])
is_hol = np.asarray(day.isin(HOL)).astype(float)
lk = pd.read_csv(CFG["data"]["zone_lookup"]).set_index("LocationID")
boro = lk.loc[ZONES, "Borough"].values
boro_code = pd.Categorical(boro, categories=sorted(set(lk.Borough.dropna()))).codes
airport = np.isin(ZONES, [1, 132, 138]).astype(float)
adj = {int(k): [zi[v] for v in vs if v in zi] for k, vs in json.load(open(CFG["data"]["adjacency"])).items()}
NB = [adj.get(int(z), []) for z in ZONES]


def shift(arr, k):
    out = np.full_like(arr, np.nan)
    if k < arr.shape[1]:
        out[:, k:] = arr[:, :arr.shape[1] - k]
    return out


def rollmean(arr, h, n):
    st = np.stack([shift(arr, h + j) for j in range(n)])
    with np.errstate(all="ignore"):
        return np.nanmean(st, axis=0)


def nbmean(arr):
    out = np.full_like(arr, np.nan)
    for i, nb in enumerate(NB):
        if nb:
            with np.errstate(all="ignore"):
                out[i] = np.nanmean(arr[nb], axis=0)
    return out


def features(h):
    """返回 {名称: (Z,T) 数组}；列 t 是目标时段，只用发布时刻（目标时段开始前 (h-1)×30 分钟）之前已结束的时段。"""
    F = {}
    for nm, arr in [("pu", PU), ("arr", ARR), ("lratio", LRATIO), ("puw", PUW), ("pug10", PUG10)]:
        for k in (1, 2, 3):
            F[f"{nm}_l{k}"] = shift(arr, h + k - 1)
        F[f"{nm}_r3"] = rollmean(arr, h, 3)
        F[f"{nm}_r6"] = rollmean(arr, h, 6)
        F[f"{nm}_d1"] = shift(arr, 48)      # 前一天同时段
        F[f"{nm}_w1"] = shift(arr, 336)     # 上周同时段
    F["rqw_d1"], F["rqw_w1"] = shift(RQW_ALL, 48), shift(RQW_ALL, 336)  # 24h 前请求的等待早已全部观测到
    F["ha_pu"], F["ha_wait"], F["tau"] = HA_PU, HA_W, np.repeat(TAU[:, None], T, 1)
    for c, v in WX.items():
        F[c] = np.tile(np.roll(v, h), (Z, 1))   # 发布时刻所在小时
    F["slot"], F["dow"] = np.tile(slot, (Z, 1)).astype(float), np.tile(dow, (Z, 1)).astype(float)
    F["holiday"] = np.tile(is_hol, (Z, 1))
    F["zone"] = np.repeat(ZONES[:, None].astype(float), T, 1)
    F["borough"] = np.repeat(boro_code[:, None].astype(float), T, 1)
    F["airport"] = np.repeat(airport[:, None], T, 1)
    NBF = {}
    for nm, arr in [("pu", PU), ("arr", ARR), ("puw", PUW)]:
        NBF[f"nb_{nm}_l1"] = nbmean(shift(arr, h))
        NBF[f"nb_{nm}_r3"] = nbmean(rollmean(arr, h, 3))
    F = {k: v.astype(np.float32) for k, v in F.items()}
    NBF = {k: v.astype(np.float32) for k, v in NBF.items()}
    return F, NBF


FLOW = [c for c in ["pu_l1", "pu_l2", "pu_l3", "pu_r3", "pu_r6", "pu_d1", "pu_w1", "arr_l1", "arr_l2", "arr_l3",
                    "arr_r3", "arr_r6", "arr_d1", "arr_w1", "lratio_l1", "lratio_l2", "lratio_l3", "lratio_r3",
                    "lratio_r6", "lratio_d1", "lratio_w1", "ha_pu", "tau", "temperature_2m", "precipitation",
                    "snowfall", "wind_speed_10m", "slot", "dow", "holiday", "zone", "borough", "airport"]]


def rows(mask_t, y):
    m = np.broadcast_to(mask_t[None, :] & ~dst_gap[None, :], (Z, T)) & ~np.isnan(y)
    return np.where(m)


def frame(D, idx, cols):
    return pd.DataFrame({c: D[c][idx].astype(np.float32) for c in cols})


def mae(y, p):
    return float(np.nanmean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.nanmean((y - p) ** 2)))


def smape(y, p):
    d = np.abs(y) + np.abs(p)
    return float(np.nanmean(np.where(d > 0, 2 * np.abs(y - p) / d, 0)) * 100)


def fit_reg(Xtr, ytr, Xva, yva, depth):
    c = CFG["models"]["xgboost"]
    m = xgb.XGBRegressor(n_estimators=c["max_rounds"], max_depth=depth, learning_rate=c["learning_rate"],
                         subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=c["n_jobs"],
                         random_state=c["seed"], early_stopping_rounds=c["early_stopping_rounds"])
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def fit_clf(Xtr, ytr, Xva, yva):
    c = CFG["models"]["xgboost"]
    pos = max(ytr.mean(), 1e-3)
    m = xgb.XGBClassifier(n_estimators=c["max_rounds"], max_depth=CFG["models"]["classifier_depth"],
                          learning_rate=c["learning_rate"], subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                          n_jobs=c["n_jobs"], random_state=c["seed"], scale_pos_weight=(1 - pos) / pos,
                          eval_metric="aucpr", early_stopping_rounds=c["early_stopping_rounds"])
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def best_threshold(y, s):
    """验证集上选使 F1 最大的阈值。"""
    qs = np.unique(np.nanquantile(s, np.linspace(0.5, 0.995, 200)))
    best = (-1, None, None, None)
    for q in qs:
        p = s >= q
        tp = (p & (y == 1)).sum()
        if p.sum() == 0:
            continue
        pr, rc = tp / p.sum(), tp / max((y == 1).sum(), 1)
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
        if f1 > best[0]:
            best = (f1, float(q), float(pr), float(rc))
    return best


def warn_metrics(y, alert, score=None):
    tp = int((alert & (y == 1)).sum()); fp = int((alert & (y == 0)).sum()); fn = int((~alert & (y == 1)).sum())
    pr = tp / (tp + fp) if tp + fp else np.nan
    rc = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * pr * rc / (pr + rc) if pr and rc and pr + rc else np.nan
    out = dict(n=int(len(y)), positives=int((y == 1).sum()), base_rate=float((y == 1).mean()) if len(y) else np.nan,
               alerts=int(alert.sum()), tp=tp, fp=fp, fn=fn, precision=pr, recall=rc, f1=f1)
    if score is not None:
        ok = np.isfinite(score)
        if 0 < (y[ok] == 1).sum() < ok.sum():
            out["pr_auc"] = float(average_precision_score(y[ok], score[ok]))
        out["score_missing"] = int((~ok).sum())
    return out


SPLITS = [("validation", M_VAL), ("exploratory_test", M_TEST)] + ([("final_test", M_FINAL)] if FINAL else [])
summary = dict(mode="final" if FINAL else "development", zones=Z, slots_total=T, dst_gap_slots=int(dst_gap.sum()),
               splits={k: v for k, v in sp.items()}, final_test=CFG["final_test"]["period"],
               xgboost_version=xgb.__version__, rows={}, chosen={}, val_thresholds={})
metric_rows, warn_rows, pred_frames = [], [], []
best_depth = {}

for h in CFG["horizons"]:
    log("horizon", h)
    F, NBF = features(h)
    D = {**F, **NBF}
    COLS_M0 = list(F.keys())
    COLS_M1 = COLS_M0 + list(NBF.keys())
    y_pu = PU
    out_pred = {}
    for tgt, Y, base in [("pickup", y_pu, ("ha_pu", "pu_l1", "pu_w1")), ("wait", WAIT, ("ha_wait", "puw_l1", "rqw_w1"))]:
        itr, iva = rows(M_TRAIN, Y), rows(M_VAL, Y)
        summary["rows"][f"{tgt}_h{h}"] = dict(train=len(itr[0]), validation=len(iva[0]))
        models = {}
        for mname, cols in [("M0", COLS_M0), ("M1", COLS_M1)]:
            Xtr, Xva = frame(D, itr, cols), frame(D, iva, cols)
            ytr, yva = Y[itr], Y[iva]
            depths = CFG["models"]["xgboost"]["depth_candidates"] if h == 1 else [best_depth[(tgt, mname)]]
            cands = []
            for dpt in depths:
                m = fit_reg(Xtr, ytr, Xva, yva, dpt)
                cands.append((mae(yva, m.predict(Xva)), dpt, m))
                log(f"  {tgt} {mname} depth={dpt} val_MAE={cands[-1][0]:.4f} rounds={m.best_iteration + 1}")
            cands.sort(key=lambda c: c[0])
            best_depth[(tgt, mname)] = cands[0][1]
            models[mname] = (cands[0][2], cols)
            IMP[f"{tgt}_h{h}_{mname}"] = {k: float(v) for k, v in cands[0][2].get_booster().get_score(importance_type="gain").items()}
            summary["chosen"][f"{tgt}_h{h}_{mname}"] = dict(depth=cands[0][1], val_mae=cands[0][0],
                                                            rounds=int(cands[0][2].best_iteration + 1))
        sel = min(models, key=lambda k: summary["chosen"][f"{tgt}_h{h}_{k}"]["val_mae"])
        summary["chosen"][f"{tgt}_h{h}_selected"] = sel
        for sname, msk in SPLITS:
            ix = rows(msk, Y)
            yt = Y[ix]
            P = {"B0": D[base[0]][ix], "B1": D[base[1]][ix], "B2": D[base[2]][ix]}
            for mname, (m, cols) in models.items():
                P[mname] = m.predict(frame(D, ix, cols))
            for mname, p in P.items():
                metric_rows.append(dict(split=sname, horizon=h, target=tgt, model=mname, n=int(np.isfinite(p).sum()),
                                        MAE=mae(yt, p), RMSE=rmse(yt, p), sMAPE=smape(yt, p)))
            out_pred[(tgt, sname)] = (ix, yt, P)
    # 长等待预警
    iva = rows(M_VAL, LONG)
    itr = rows(M_TRAIN, LONG)
    wsel = summary["chosen"][f"wait_h{h}_selected"]
    clfs = {}
    for cname, cols in [("C_flow", FLOW), ("C_full", COLS_M1)]:
        clfs[cname] = (fit_clf(frame(D, itr, cols), LONG[itr], frame(D, iva, cols), LONG[iva]), cols)
        IMP[f"alert_h{h}_{cname}"] = {k: float(v) for k, v in clfs[cname][0].get_booster().get_score(importance_type="gain").items()}
        log(f"  classifier {cname} done")
    # 阈值：验证集
    ixv, ytv, Pv = out_pred[("wait", "validation")]
    yv = LONG[ixv]
    scores_v = {"R_reg": Pv[wsel] - D["tau"][ixv], "R_ha": Pv["B0"] - D["tau"][ixv]}
    for cname, (m, cols) in clfs.items():
        scores_v[cname] = m.predict_proba(frame(D, ixv, cols))[:, 1]
    thr = {}
    for k, s in scores_v.items():
        f1, q, pr, rc = best_threshold(yv, s)
        thr[k] = q
        summary["val_thresholds"][f"h{h}_{k}"] = dict(threshold=q, val_f1=f1, val_precision=pr, val_recall=rc)
    for sname, msk in SPLITS:
        ix, yt, P = out_pred[("wait", sname)]
        yl = LONG[ix]
        sc = {"R_reg": P[wsel] - D["tau"][ix], "R_ha": P["B0"] - D["tau"][ix]}
        for cname, (m, cols) in clfs.items():
            sc[cname] = m.predict_proba(frame(D, ix, cols))[:, 1]
        for k, s in sc.items():
            warn_rows.append(dict(split=sname, horizon=h, method=k, threshold=thr[k],
                                  **warn_metrics(yl, s >= thr[k], s)))
        # 逐条预测输出（等待）
        df = pd.DataFrame({"target_start": TS[ix[1]], "zone_id": ZONES[ix[0]], "horizon": h, "split": sname,
                           "actual_wait_min": yt, "wait_trips": G["req_wait_n"][ix].astype(int),
                           "threshold_wait_min": D["tau"][ix], "long_wait": yl.astype(int)})
        for mname, p in P.items():
            df[f"wait_{mname}"] = p.astype(np.float32)
        for k, s in sc.items():
            df[f"score_{k}"] = s.astype(np.float32)
            df[f"alert_{k}"] = (s >= thr[k]).astype(np.int8)
        df["precip_mm"] = WX["precipitation"][ix[1]]
        df["holiday"] = is_hol[ix[1]].astype(np.int8)
        pred_frames.append(("wait", df))
        ix, yt, P = out_pred[("pickup", sname)]
        df = pd.DataFrame({"target_start": TS[ix[1]], "zone_id": ZONES[ix[0]], "horizon": h, "split": sname,
                           "actual_pickups": yt.astype(int)})
        for mname, p in P.items():
            df[f"pickup_{mname}"] = p.astype(np.float32)
        pred_frames.append(("pickup", df))
    # RQ3：同期流量代理与等待异常的秩相关（验证 + 探索性测试）
    if h == 1:
        m = (M_VAL | M_TEST)[None, :] & ~np.isnan(WAIT)
        anom = (WAIT - HA_W)[m]
        rq3 = {}
        for nm, arr in [("lratio_same_slot", LRATIO), ("pickups_same_slot", PU), ("arrivals_same_slot", ARR),
                        ("pickup_anomaly", PU - HA_PU)]:
            v = arr[m]
            ok = np.isfinite(v) & np.isfinite(anom)
            rq3[nm] = float(spearmanr(v[ok], anom[ok]).correlation)
        summary["rq3_spearman_vs_wait_anomaly"] = rq3
    del F, NBF, D

metrics = pd.DataFrame(metric_rows)
warn = pd.DataFrame(warn_rows)
metrics.to_csv(f"{OUT}/metrics.csv", index=False, encoding="utf-8-sig")
warn.to_csv(f"{OUT}/warning_metrics.csv", index=False, encoding="utf-8-sig")
P_wait = pd.concat([d for k, d in pred_frames if k == "wait"])
P_pu = pd.concat([d for k, d in pred_frames if k == "pickup"])
P_wait.to_parquet(f"{OUT}/predictions_wait.parquet", index=False)
P_pu.to_parquet(f"{OUT}/predictions_pickup.parquet", index=False)

# 分场景：探索性测试（及最终测试）
SC = []
for sname in [s for s, _ in SPLITS if s != "validation"]:
    pw = P_wait[P_wait.split == sname]
    pp = P_pu[P_pu.split == sname]
    lk_b = lk.Borough.to_dict()
    for h in CFG["horizons"]:
        wsel = summary["chosen"][f"wait_h{h}_selected"]
        psel = summary["chosen"][f"pickup_h{h}_selected"]
        a_ = pw[pw.horizon == h]
        b_ = pp[pp.horizon == h]
        hr_a, hr_b = a_.target_start.dt.hour, b_.target_start.dt.hour
        wd_a, wd_b = a_.target_start.dt.dayofweek, b_.target_start.dt.dayofweek
        scen = {
            "全部": (np.ones(len(a_), bool), np.ones(len(b_), bool)),
            "降水 ≥0.5 mm/h": (a_.precip_mm.values >= 0.5, None),
            "节假日": (a_.holiday.values == 1, None),
            "机场分区": (a_.zone_id.isin([1, 132, 138]).values, b_.zone_id.isin([1, 132, 138]).values),
            "曼哈顿": (a_.zone_id.map(lk_b).eq("Manhattan").values, b_.zone_id.map(lk_b).eq("Manhattan").values),
            "深夜 0–5 时": (hr_a.lt(6).values, hr_b.lt(6).values),
            "早高峰 7–9 时": (hr_a.between(7, 9).values, hr_b.between(7, 9).values),
            "晚高峰 16–19 时": (hr_a.between(16, 19).values, hr_b.between(16, 19).values),
            "周末": (wd_a.ge(5).values, wd_b.ge(5).values),
        }
        # 降水、节假日也对上车行程量统计：按时间对齐
        pre = pd.Series(WX["precipitation"], index=TS)
        scen["降水 ≥0.5 mm/h"] = (scen["降水 ≥0.5 mm/h"][0], b_.target_start.map(pre).ge(0.5).values)
        scen["节假日"] = (scen["节假日"][0], b_.target_start.dt.normalize().isin(HOL).values)
        base_w = mae(a_.actual_wait_min.values, a_[f"wait_{wsel}"].values)
        base_p = mae(b_.actual_pickups.values, b_[f"pickup_{psel}"].values)
        for nm, (ma, mb) in scen.items():
            if ma.sum() == 0:
                continue
            x = a_[ma]
            w_ = warn_metrics(x.long_wait.values, x["alert_R_reg"].values == 1)
            wm = mae(x.actual_wait_min.values, x[f"wait_{wsel}"].values)
            pm = mae(b_[mb].actual_pickups.values, b_[mb][f"pickup_{psel}"].values) if mb is not None and mb.sum() else np.nan
            SC.append(dict(split=sname, horizon=h, scenario=nm, wait_rows=int(ma.sum()), wait_MAE=wm,
                           wait_MAE_ratio=wm / base_w, pickup_rows=int(mb.sum()) if mb is not None else 0,
                           pickup_MAE=pm, pickup_MAE_ratio=pm / base_p,
                           long_wait_rate=w_["base_rate"], alert_precision=w_["precision"],
                           alert_recall=w_["recall"], alert_f1=w_["f1"]))
pd.DataFrame(SC).to_csv(f"{OUT}/scenario_metrics.csv", index=False, encoding="utf-8-sig")

pd.DataFrame({"zone_id": ZONES, "zone": lk.loc[ZONES, "Zone"].values, "borough": boro,
              "train_mean_pickups_per_30min": zmean.loc[ZONES].values,
              "long_wait_threshold_min": TAU}).to_csv(f"{OUT}/zone_thresholds.csv", index=False, encoding="utf-8-sig")
summary["seconds"] = round(time.time() - T0)
json.dump(IMP, open(f"{OUT}/feature_importance.json", "w"), indent=1)
json.dump(summary, open(f"{OUT}/run_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
log("done")
print(metrics.round(4).to_string())
print(warn.round(4).to_string())
