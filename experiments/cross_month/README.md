# 20 区跨月复验

独立补充实验：用 2025 年 6 月的数据确定分区、训练模型并选告警门槛，固定后在 9 月复验。9 月前 7 天仅提供历史输入。本目录不参与 235 区主实验或在线服务。

在本目录建立 data、results、models 三个子目录。将下列 NYC TLC 公开文件下载到 data 目录，按链接文字命名：

- [june.parquet](https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2025-06.parquet)
- [september.parquet](https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2025-09.parquet)
- [taxi_zone_lookup.csv](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)
- [taxi_zones.zip](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip)

在单独的虚拟环境中依次运行：

```bash
python -m pip install -r requirements.txt
python src/train.py
python src/transfer.py
python src/audit.py
```

结果写入 results。安装 Node.js 后可用 `node src/check.mjs . --fast` 检查网页端推理与逐条记录是否一致。
