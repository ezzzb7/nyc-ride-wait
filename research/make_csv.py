"""把结果文件夹里的 parquet 预测表合并并转成 CSV（加 issue_time 列）。用法：python research/make_csv.py research/outputs_final"""
import glob, sys
import pandas as pd
d = sys.argv[1] if len(sys.argv) > 1 else "outputs"
parts = sorted(glob.glob(f"{d}/predictions_wait_*.parquet")) or [f"{d}/predictions_wait.parquet"]
for name, files in [("predictions_wait", parts), ("predictions_pickup", [f"{d}/predictions_pickup.parquet"])]:
    x = pd.concat([pd.read_parquet(f) for f in files])
    x.insert(1, "issue_time", x.target_start - pd.to_timedelta((x.horizon - 1) * 30, unit="min"))
    for c in ("target_start", "issue_time"):
        x[c] = x[c].dt.strftime("%Y-%m-%d %H:%M")
    x.round(4).to_csv(f"{d}/{name}.csv", index=False, encoding="utf-8-sig")
    print(name, len(x))
