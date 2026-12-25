# 纽约网约车等待时长预测与长等待预警

**[观看在线天气推理演示（MP4）](demo/online-weather.mp4)** · [下载视频](https://raw.githubusercontent.com/ezzzb7/nyc-ride-wait/main/demo/online-weather.mp4)

基于纽约 TLC 公开的高容量网约车行程数据（2025 年 1–7 月，约 1.41 亿条），在 235 个出租车分区、30 分钟粒度上预测未来 0–30 分钟和 30–60 分钟各区的**上车量**与**平均等待时长**，并提前标出可能出现**长等待**的区域和时段。

项目包含三部分：

- **研究实验**（`research/`）：从逐单记录汇总分区 × 30 分钟数据，比较 3 个基线、2 个 XGBoost 预测模型和 4 种长等待预警方法，用封存的 7 月数据做最终测试。
- **在线预测服务**（`online/`）：FastAPI 后端 + 网页前端，现场调用模型推理。支持两种模式：用 7 月历史数据逐时刻回放验证，以及读取纽约实时天气做预测。
- **离线演示页**（`demo/`）：两份独立 HTML，分别展示原研究的 7 月回放和轻量模型的历史预测、天气情景。下载后在浏览器中打开，无需联网。

> 快速查看：下载仓库 ZIP 并解压，打开 `demo/长等待预警Demo.html` 对照答辩案例。天气情景是预计算结果；只有启动在线服务才会请求天气并运行模型。

## 方法概要

| 项目 | 说明 |
| --- | --- |
| 预测目标 | 区域上车量（按上车时段）；请求至上车的平均等待时长（按请求时段，分钟） |
| 长等待定义 | 某时段平均等待 ≥ 该区训练期等待的第 90 百分位 |
| 特征 | 发布时刻之前已结束时段的上车量、到达量、已完成上车的等待；滞后 1/2/3/48/336 个时段；日历；相邻分区；天气 |
| 防泄漏 | 近期等待只统计发布前已上车的记录；按请求时段汇总的历史等待仅用前一天和上周同期值；所有切分、阈值规则、模型候选写在 `research/config.yaml` |
| 时间切分 | 训练 1/8–4/30，验证 5 月（选参数和告警阈值），探索性测试 6 月，最终测试 7 月（封存，只运行一次） |
| 模型 | 基线：同时段历史均值 / 最近值 / 上周同时段；XGBoost 回归（本区特征、加相邻分区）；长等待分类（只用流量 / 全特征） |

## 主要结果（2025 年 7 月最终测试，提前 30 分钟）

| 指标 | 最好基线 | XGBoost |
| --- | --- | --- |
| 上车量 MAE（单 / 区域半小时） | 9.70 | **7.86**（−19.0%） |
| 等待 MAE（分钟） | 0.707 | **0.601**（−15.0%） |
| 长等待预警 F1 | 0.373（历史均值） | **0.498**（全特征分类） |

只用上车量、到达量等流量指标做预警时 F1 为 0.372，说明需求流量本身对等待异常的解释力有限。事先设定的四项判定标准全部通过，4–7 月按月滚动评价的结论一致。

在线服务的模型只使用运行时能获得的输入，因此是独立训练的轻量模型：

| 在线模型 | 输入 | 测试期 | 上车量 MAE | 等待 MAE | 预警 F1 |
| --- | --- | --- | --- | --- | --- |
| 历史回放模型 | 发布时刻前的上车量、日历、分区 | 7/21–7/31 | 7.90 | 0.738 | 0.366 |
| 天气模型 | 时段、星期、分区、上一小时天气 | 7/26–7/31 | 14.31 | 0.757 | 0.292 |

（均为提前 30 分钟。）

**局限：** 数据只包含已完成的行程，看不到取消和未应答的需求；在线服务没有接入平台实时订单，天气模型只用 2025 年 7 月数据训练，不代表其他季节的实时准确率；风险分数是分类器输出，未经概率校准。详细分析见 [`docs/项目报告.md`](docs/项目报告.md)。

## 目录结构

```
├── demo/
│   ├── online-weather.mp4          在线天气推理演示录像
│   ├── 网约车长等待预警_演示.html   离线演示页（直接打开）
│   ├── 长等待预警Demo.html          原研究 7 月逐区回放
│   ├── template.html               演示页模板
│   └── export_offline.py           用模型重新生成演示页
├── online/
│   ├── app.py                      FastAPI 服务（含网页 index.html）
│   ├── engine.py                   历史回放模型：特征构造与推理
│   ├── live_engine.py              天气模型：读取实时天气并推理
│   ├── train.py / train_live.py    重新训练两套在线模型
│   ├── models/replay、models/live  已训练的模型与测试指标
│   ├── zones.json                  235 个研究分区及其长等待阈值
│   ├── test_online.py              接口与时间截断测试
│   └── check_server.py             逐个检查运行中服务的接口
├── research/
│   ├── nyc_aggregate.py            逐单记录 → 分区 × 30 分钟汇总
│   ├── export_panel.py             导出半小时研究面板
│   ├── run_experiment.py           特征、基线、XGBoost、预警与评价
│   ├── config.yaml                 时间切分、阈值规则、模型候选
│   ├── common_sample.py / make_csv.py  共同样本比较、预测结果转 CSV
│   └── build_demo.py               用实验结果生成逐区回放页
├── scripts/
│   ├── download_data.py            自动下载数据并生成中间文件
│   ├── build_zones.py              分区边界 → 地图与相邻分区表
│   └── build_history.py            7 月汇总表 → 在线服务历史数组
├── docs/                         项目报告
├── data/                           数据目录（不随仓库提供，由脚本下载生成）
└── requirements.txt
```

## 使用方式

### 1. 查看演示

直接用浏览器打开 `demo/网约车长等待预警_演示.html`。页面分 6 步：

1. **历史回放**：选一个发布时刻，查看模型预先计算的上车量、等待和长等待风险
2. **推进时钟**：每次前进 30 分钟，查看下一个时刻的结果
3. **揭晓实际**：显示实际值，按命中、误报、漏报给分区着色
4. **区域详情**：单个分区全天的实际等待与预测曲线
5. **天气情景**：同一时刻在晴、小雨、大雨下的预警区域数
6. **指标与边界**

快捷键：`←` `→` 翻页，`1`–`6` 跳转，空格推进 30 分钟，`V` 揭晓或隐藏实际值，`R` 重置，`F` 全屏。

### 2. 安装环境

需要 Python 3.10 及以上。

```bash
git clone https://github.com/ezzzb7/nyc-ride-wait.git
cd nyc-ride-wait
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. 下载数据

数据集不随仓库提供，运行下载脚本自动获取（来源：[NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)、[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)）：

| 命令 | 下载内容 | 大小 | 可以做什么 |
| --- | --- | --- | --- |
| `python scripts/download_data.py --meta` | 分区表、分区边界、天气 | 约 3 MB | 运行在线服务的实时天气预测和地图 |
| `python scripts/download_data.py --online` | 以上 + 2025 年 7 月行程 | 约 0.5 GB | 以上 + 历史回放验证、重新训练在线模型、重新生成演示页 |
| `python scripts/download_data.py` | 以上 + 2025 年 1–7 月行程 | 约 3.4 GB | 以上 + 复现全部研究实验 |

脚本会自动完成后续处理：生成分区地图和相邻分区表，把行程汇总为分区 × 30 分钟表（`data/agg/`），并生成在线服务使用的 7 月历史数组。已下载的文件会跳过，中断后再次运行会断点续传。汇总完成后，`data/raw/` 中的原始行程可以删除。

下载后 `data/` 的内容：

```
data/
├── raw/fhvhv_tripdata_2025-MM.parquet   原始行程记录
├── agg/agg2_2025-MM.parquet             分区 × 30 分钟汇总表（及数据质量记录 dq2_*.json）
├── history_2025-07.npz                  在线服务使用的 7 月上车量与等待数组
├── taxi_zone_lookup.csv、taxi_zones.zip  TLC 分区名称表与边界
├── zone_map.json、zone_adjacency.json   分区地图、相邻分区表
└── weather_nyc_2025.json                逐小时天气
```

### 4. 运行在线预测服务

```bash
python online/app.py
```

浏览器打开 http://127.0.0.1:8000 ，接口文档在 http://127.0.0.1:8000/docs 。

- **实时预测**：读取 Open-Meteo 纽约上一整点天气，以半小时整点为基准，预测 30 / 60 分钟后开始的半小时内各区的上车量与等待，并给出预警（需要联网）。
- **历史在线验证**：在 2025 年 7 月 21–31 日任选发布时刻，服务器现场推理，可以推进时钟、揭晓实际值（需要 `--online` 数据）。

主要接口：

| 接口 | 说明 |
| --- | --- |
| `GET /api/live?h=1` | 天气接口以发布时间为基准，`h=1` 为 30–60 分钟，`h=2` 为 60–90 分钟；历史回放则为 0–30 与 30–60 分钟 |
| `POST /api/predict` | `{"issue": 1245, "h": 1}`：在第 issue 个半小时发布时刻推理；也可用 `mode: "external"` 传入自己的上车量历史 |
| `GET /api/actual?issue=1245&h=1` | 对应目标时段的实际值（与预测分开返回） |
| `GET /api/metrics` | 两套在线模型的测试指标 |

服务运行时，可以在另一个终端用 `python online/check_server.py` 检查所有接口。

### 5. 重新训练在线模型、重新生成演示页

需要 `--online` 数据。

```bash
python online/train.py          # 历史回放模型 → online/models/replay/
python online/train_live.py     # 天气模型 → online/models/live/
python online/test_online.py    # 接口、时间截断、外部输入测试
python demo/export_offline.py   # 用当前模型重新生成 demo/网约车长等待预警_演示.html
```

### 6. 复现研究实验

需要完整数据（不带参数运行下载脚本）。

```bash
python research/export_panel.py             # 半小时研究面板（可选）
python research/run_experiment.py           # 开发模式：训练 → 5 月验证 → 6 月探索性测试
python research/run_experiment.py --final   # 7 月最终测试，结果写到 research/outputs_final/
python research/common_sample.py            # 五种方法共同样本上的等待 MAE
python research/build_demo.py research/outputs_final research/长等待预警Demo.html   # 逐区回放页
```

附加的 [20 区跨月复验](experiments/cross_month/) 使用独立的数据划分与评价，不能将其分数直接与 235 区主实验比较。

## 数据说明与补充实验

- 行程数据来自 TLC 高容量网约车（FHVHV）记录，时间为纽约当地时间。等待时长 = 上车时间 − 请求时间，只保留 0–2 小时的记录。2025-03-09 夏令时缺失的两个时段标为缺失。
- 研究分区为训练期平均每 30 分钟上车量 ≥ 5 的 235 个分区。某时段有效等待样本少于 5 条时，等待目标记为缺失。
- 天气为 Open-Meteo 历史再分析数据，作为实时观测的替代；Open-Meteo 会不定期修订历史数据，重新下载的数值可能有极小差异。
- 数据使用须遵守 TLC 与 Open-Meteo 各自的使用条款。
