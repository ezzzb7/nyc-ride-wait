"""生成离线 Demo 页面（长等待预警Demo.html）。

用法：python research/build_demo.py research/outputs_final research/长等待预警Demo.html
需要 data/zone_map.json（分区边界）与同目录下的 demo_template.html（页面模板）。
读取最终运行输出：predictions_wait.parquet、predictions_pickup.parquet、
metrics.csv、warning_metrics.csv、zone_thresholds.csv；只使用 7 月最终测试（final_test）。
"""
import base64, gzip, json, os, sys
import numpy as np, pandas as pd

fdir, dst = sys.argv[1:3]
here = os.path.dirname(os.path.abspath(__file__))
zt = pd.read_csv(f'{fdir}/zone_thresholds.csv').sort_values('zone_id')
ZONES = [{'id': int(r.zone_id), 'n': r.zone, 'b': r.borough, 'tau': round(float(r.long_wait_threshold_min), 2)} for r in zt.itertuples()]
zi = {z['id']: i for i, z in enumerate(ZONES)}
Z = len(ZONES)

# ---------- 逐条预测 -> 压缩数组（等待×100、上车量预测×10、告警与标签位）
w = pd.read_parquet(f'{fdir}/predictions_wait.parquet').query("split=='final_test'")
p = pd.read_parquet(f'{fdir}/predictions_pickup.parquet').query("split=='final_test'")
start = w.target_start.min().normalize(); days = (w.target_start.max().normalize() - start).days + 1; S = days * 48
idx = lambda ts: ((ts - start) / pd.Timedelta('30min')).astype(int).to_numpy()
wa = np.full((Z, S), -1, np.int16); wp = np.full((2, Z, S), -1, np.int16); fl = np.zeros((Z, S), np.uint8)
pa = np.zeros((Z, S), np.uint16); pp = np.zeros((2, Z, S), np.uint16)
for h in (1, 2):
    x = w[w.horizon == h]; r = x.zone_id.map(zi).to_numpy(); c = idx(x.target_start)
    wa[r, c] = np.round(x.actual_wait_min.to_numpy() * 100).astype(np.int16)
    wp[h - 1, r, c] = np.round(x.wait_M1.to_numpy() * 100).astype(np.int16)
    fl[r, c] |= (x.alert_R_reg.to_numpy().astype(np.uint8) << (2 * (h - 1))) | \
                (x.alert_C_full.to_numpy().astype(np.uint8) << (2 * (h - 1) + 1)) | \
                (x.long_wait.to_numpy().astype(np.uint8) << 4)
    x = p[p.horizon == h]; r = x.zone_id.map(zi).to_numpy(); c = idx(x.target_start)
    pa[r, c] = x.actual_pickups.to_numpy().astype(np.uint16)
    pp[h - 1, r, c] = np.clip(np.round(x.pickup_M1.to_numpy() * 10), 0, 65535).astype(np.uint16)
blob = base64.b64encode(gzip.compress(b''.join(a.tobytes() for a in (wa, wp, pa, pp, fl)), 9)).decode()
RP = {'start': str(start.date()), 'days': days, 'blob': blob}

# ---------- 分区边界（纽约州平面坐标 -> SVG）
raw = json.load(open(os.path.join(here, '..', 'data', 'zone_map.json'), encoding='utf-8'))
pts = [q for z in raw for part in z['parts'] for q in part]
x0, x1 = min(q[0] for q in pts), max(q[0] for q in pts); y0, y1 = min(q[1] for q in pts), max(q[1] for q in pts)
W = 600.0; sc = W / (x1 - x0); H = (y1 - y0) * sc
def path(parts):
    out = []
    for part in parts:
        seq, last = [], None
        for x, y in part:
            q = (round((x - x0) * sc, 1), round((y1 - y) * sc, 1))
            if last is None or abs(q[0] - last[0]) + abs(q[1] - last[1]) >= 0.6:
                seq.append(q); last = q
        if len(seq) >= 3:
            out.append('M' + 'L'.join(f'{a:g} {b:g}' for a, b in seq) + 'Z')
    return ''.join(out)
MAP = [{'id': z['zone_id'], 'n': z['zone'], 'b': z['borough'], 'd': path(z['parts'])} for z in raw]

# ---------- 关键结果（7 月，提前 30 分钟）
m = pd.read_csv(f'{fdir}/metrics.csv').query("split=='final_test' and horizon==1")
a = pd.read_csv(f'{fdir}/warning_metrics.csv').query("split=='final_test' and horizon==1").set_index('method')
mae = lambda t, k: float(m[(m.target == t) & (m.model == k)].MAE.iloc[0])
KPI = {'wait_b0': mae('wait', 'B0'), 'wait_m1': mae('wait', 'M1'), 'pu_b0': mae('pickup', 'B0'), 'pu_m1': mae('pickup', 'M1'),
       'f1': {k: float(a.f1[k]) for k in ('R_ha', 'C_flow', 'R_reg', 'C_full')},
       'prec': float(a.precision['R_reg']), 'rec': float(a.recall['R_reg']), 'base': float(a.base_rate['R_reg'])}

# ---------- 默认视图：7 月 4 日命中最多的时刻
day0 = 3; sl = day0 * 48 + np.arange(48)
hit = ((fl & 1) > 0) & (((fl >> 4) & 1) > 0)
slot0 = int(np.argmax(hit[:, sl].sum(0)))
score = hit[:, sl].sum(1) + 100 * hit[:, day0 * 48 + slot0] + 5 * np.array([z['b'] == 'Manhattan' for z in ZONES])
DEF = {'day': day0, 'slot': slot0, 'zone': ZONES[int(np.argmax(score))]['id']}

page = open(os.path.join(here, 'demo_template.html'), encoding='utf-8').read()
for k, v in {'__MAP__': json.dumps(MAP, ensure_ascii=False, separators=(',', ':')),
             '__ZONES__': json.dumps(ZONES, ensure_ascii=False, separators=(',', ':')),
             '__KPI__': json.dumps(KPI), '__REPLAY__': json.dumps(RP), '__VB__': f'0 0 {W:.0f} {H:.0f}', '__DEF__': json.dumps(DEF)}.items():
    page = page.replace(k, v)
open(dst, 'w', encoding='utf-8').write(page)
print('written', dst, len(page) // 1024, 'KB')
