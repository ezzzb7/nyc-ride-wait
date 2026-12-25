"""自动下载项目所需的公开数据，并生成后续步骤需要的中间文件。

数据来源
  * 纽约 TLC 高容量网约车行程记录（FHVHV）  fhvhv_tripdata_2025-MM.parquet，每月约 0.5 GB
  * TLC 出租车分区名称表与分区边界           taxi_zone_lookup.csv、taxi_zones.zip
  * Open-Meteo 历史逐小时天气（纽约，2025 年 1–7 月）

用法（在仓库根目录运行）
  python scripts/download_data.py            完整数据：2025 年 1–7 月行程（约 3.4 GB）+ 分区 + 天气，
                                             并汇总为分区 × 30 分钟表、生成在线服务历史数组
  python scripts/download_data.py --online   只下载 7 月行程（约 0.5 GB）+ 分区 + 天气：
                                             足够运行在线服务的历史验证、重新训练在线模型、重新生成演示页
  python scripts/download_data.py --meta     只下载分区与天气（几 MB），不含行程
其他选项
  --months 2025-05 2025-06   指定要下载的月份（覆盖上面的默认月份）
  --no-aggregate             只下载，不做汇总
  --force                    重新下载已存在的文件

原始行程保存在 data/raw/，汇总完成后可自行删除。已下载完整的文件会自动跳过；中断后再次运行会从断点继续。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
AGG = DATA / "agg"

TLC = "https://d37ci6vzurychx.cloudfront.net"
TRIP_URL = TLC + "/trip-data/fhvhv_tripdata_{month}.parquet"
META = {
    "taxi_zone_lookup.csv": TLC + "/misc/taxi_zone_lookup.csv",
    "taxi_zones.zip": TLC + "/misc/taxi_zones.zip",
}
ALL_MONTHS = [f"2025-{m:02d}" for m in range(1, 8)]
ONLINE_MONTHS = ["2025-07"]

WEATHER_FILE = "weather_nyc_2025.json"
WEATHER_PARAMS = {
    "latitude": 40.78, "longitude": -73.97,          # 曼哈顿中部所在的 Open-Meteo 网格
    "start_date": "2025-01-01", "end_date": "2025-07-31",
    "hourly": "temperature_2m,precipitation,rain,snowfall,wind_speed_10m,weather_code",
    "timezone": "America/New_York",
    "elevation": "nan",                               # 使用网格自身高程，不做高程订正
}
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(WEATHER_PARAMS)

UA = {"User-Agent": "nyc-ridehail-longwait/1.0 (course project data downloader)"}


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def remote_size(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60) as r:
            return int(r.headers.get("Content-Length") or 0) or None
    except Exception:
        return None


def download(url, dst: Path, force=False, retries=5):
    """流式下载到 dst；支持断点续传，大小与服务器一致才算完成。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = remote_size(url)
    if dst.exists() and not force and (total is None or dst.stat().st_size == total):
        print(f"  已存在，跳过  {dst.relative_to(ROOT)}")
        return
    part = dst.with_name(dst.name + ".part")
    if force and part.exists():
        part.unlink()
    for attempt in range(1, retries + 1):
        done = part.stat().st_size if part.exists() else 0
        headers = dict(UA, **({"Range": f"bytes={done}-"} if done else {}))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if done and r.status != 206:          # 服务器不支持续传：从头下载
                    done = 0
                mode = "ab" if done else "wb"
                last = 0.0
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 0.5:
                            last = time.time()
                            pct = f"{done / total * 100:5.1f}%" if total else ""
                            print(f"\r  下载 {dst.name}  {pct}  {human(done)}" + (f" / {human(total)}" if total else ""),
                                  end="", flush=True)
            print()
            if total and part.stat().st_size != total:
                raise IOError(f"大小不符：{part.stat().st_size} / {total}")
            os.replace(part, dst)
            print(f"  完成  {dst.relative_to(ROOT)}  ({human(dst.stat().st_size)})")
            return
        except Exception as e:
            print(f"\n  第 {attempt} 次下载失败：{e}")
            if attempt == retries:
                raise SystemExit(f"无法下载 {url}，请检查网络后重新运行（已下载部分会保留并续传）。")
            time.sleep(min(30, 3 * attempt))


def fetch_weather(force=False):
    dst = DATA / WEATHER_FILE
    if dst.exists() and not force:
        print(f"  已存在，跳过  {dst.relative_to(ROOT)}")
        return
    with urllib.request.urlopen(urllib.request.Request(WEATHER_URL, headers=UA), timeout=120) as r:
        d = json.load(r)
    n = len(d["hourly"]["time"])
    if n != 5088:                                     # 2025-01-01 至 2025-07-31，共 212 天 × 24 小时
        raise SystemExit(f"天气数据条数异常：{n}")
    dst.write_text(json.dumps(d), encoding="utf-8")
    print(f"  完成  {dst.relative_to(ROOT)}  ({n} 小时)")


def run(script, *args):
    print(f"\n$ python {script} {' '.join(args)}")
    subprocess.run([sys.executable, str(ROOT / script), *args], check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--online", action="store_true", help="只下载 2025-07 行程")
    g.add_argument("--meta", action="store_true", help="只下载分区与天气")
    g.add_argument("--months", nargs="+", metavar="YYYY-MM", help="指定月份")
    ap.add_argument("--no-aggregate", action="store_true", help="只下载，不汇总")
    ap.add_argument("--force", action="store_true", help="重新下载已存在的文件")
    a = ap.parse_args()
    months = [] if a.meta else ONLINE_MONTHS if a.online else (a.months or ALL_MONTHS)

    print("1/4 分区名称表与分区边界")
    for name, url in META.items():
        download(url, DATA / name, a.force)
    run("scripts/build_zones.py")

    print("\n2/4 历史天气（Open-Meteo）")
    fetch_weather(a.force)

    if not months:
        print("\n完成（未下载行程数据）。")
        return
    need = sum(remote_size(TRIP_URL.format(month=m)) or 0 for m in months)
    free = shutil.disk_usage(DATA).free
    print(f"\n3/4 行程记录：{', '.join(months)}  共约 {human(need)}（磁盘剩余 {human(free)}）")
    if need and free < need * 1.1:
        raise SystemExit("磁盘空间不足。")
    for m in months:
        download(TRIP_URL.format(month=m), RAW / f"fhvhv_tripdata_{m}.parquet", a.force)

    if a.no_aggregate:
        print("\n完成（未汇总）。之后可运行：python research/nyc_aggregate.py " + " ".join(months))
        return
    print("\n4/4 汇总为分区 × 30 分钟表")
    todo = [m for m in months if a.force or not (AGG / f"agg2_{m}.parquet").exists()]
    if todo:
        run("research/nyc_aggregate.py", *todo)
    else:
        print("  汇总表均已存在，跳过")
    if (AGG / "agg2_2025-07.parquet").exists():
        run("scripts/build_history.py")
    print(f"\n完成。原始行程保存在 {RAW.relative_to(ROOT)}/，如不再需要可删除。")


if __name__ == "__main__":
    main()
