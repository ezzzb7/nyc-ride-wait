"""由 TLC 出租车分区边界（taxi_zones.zip）生成分区地图与相邻分区表。

输出：
  data/zone_map.json       每个分区的边界折线（纽约州平面坐标，英尺），供 Demo 画地图
  data/zone_adjacency.json 相邻分区表：两个分区边界相距不超过 50 英尺即视为相邻

用法：python scripts/build_zones.py   （download_data.py 会自动调用）
"""
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import shapefile                      # pyshp
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TOL_FT = 50


def read_shapes(zip_path):
    z = zipfile.ZipFile(zip_path)
    name = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
    r = shapefile.Reader(shp=io.BytesIO(z.read(name + ".shp")), shx=io.BytesIO(z.read(name + ".shx")),
                         dbf=io.BytesIO(z.read(name + ".dbf")), encoding="utf-8")
    for sr in r.iterShapeRecords():
        rec = sr.record.as_dict()
        pts, idx = sr.shape.points, list(sr.shape.parts) + [len(sr.shape.points)]
        parts = [pts[idx[i]:idx[i + 1]] for i in range(len(idx) - 1)]
        yield int(rec["LocationID"]), rec["zone"], rec["borough"], parts


def main():
    zones = defaultdict(lambda: {"parts": []})
    for zid, name, borough, parts in read_shapes(DATA / "taxi_zones.zip"):
        z = zones[zid]
        z.update(zone_id=zid, zone=name, borough=borough)
        z["parts"] += [[[round(x, 1), round(y, 1)] for x, y in p] for p in parts]
    ids = sorted(zones)
    zone_map = [{"zone_id": i, "zone": zones[i]["zone"], "borough": zones[i]["borough"], "parts": zones[i]["parts"]} for i in ids]
    (DATA / "zone_map.json").write_text(json.dumps(zone_map, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    geoms = [unary_union([Polygon(p).buffer(0) for p in zones[i]["parts"] if len(p) >= 3]) for i in ids]
    tree = STRtree(geoms)
    adj = {}
    for k, g in zip(ids, geoms):
        near = tree.query(g.buffer(TOL_FT))
        adj[str(k)] = sorted(ids[j] for j in near if ids[j] != k and g.distance(geoms[j]) <= TOL_FT)
    (DATA / "zone_adjacency.json").write_text(json.dumps(adj), encoding="utf-8")
    print(f"zone_map.json: {len(zone_map)} zones; zone_adjacency.json: {sum(map(len, adj.values())) // 2} pairs")


if __name__ == "__main__":
    main()
