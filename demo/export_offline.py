"""生成离线演示页 demo/网约车长等待预警_演示.html（不需要服务器，双击即可打开）。

运行：python demo/export_offline.py
需要：data/history_2025-07.npz、data/zone_map.json（python scripts/download_data.py --online 会生成）
页面内容：
  历史在线验证 —— 在线模型对 2025 年 7 月 21–31 日每个发布时刻的推理（与 /api/predict 相同），以及对应实际值；
  实时预测     —— 天气模型在晴、小雨、大雨三种 7 月典型天气下，工作日 / 周末各 48 个时段的推理（与 /api/live 相同）。
"""
import base64, gzip, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'online'))
from engine import ZONES, IDS, TAU, START, HISTORY, DATA, MODELS, features, load_models  # noqa: E402
from xgboost import XGBRegressor, XGBClassifier  # noqa: E402

D = np.load(HISTORY); P, W = D['pickup'], D['wait']
T = P.shape[1]                       # 1488 = 31 天 × 48
I0 = 20 * 48                         # 7 月 21 日 00:00，在线模型测试期起点
MET = json.loads((MODELS / 'metrics.json').read_text())
Z = len(IDS)

def b64(a): return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()

# ---------- 1. 历史在线验证：逐发布时刻现场推理
replay = {'start': '2025-07-21T00:00', 'issues': T - I0, 'thr': {}, 'metrics': MET}
for h in (1, 2):
    issues = [i for i in range(I0, T) if i + h - 1 < T]
    X = np.concatenate([features(P[:, :i], i, h) for i in issues])
    a, b, c = load_models(h)
    p = np.maximum(a.predict(X), 0).reshape(len(issues), Z)
    w = np.maximum(b.predict(X), 0).reshape(len(issues), Z)
    r = c.predict_proba(X)[:, 1].reshape(len(issues), Z)
    pad = (T - I0) - len(issues)
    if pad:
        p = np.vstack([p, np.zeros((pad, Z))]); w = np.vstack([w, np.zeros((pad, Z))]); r = np.vstack([r, np.zeros((pad, Z))])
    replay[f'p{h}'] = b64(np.clip(np.round(p * 10), 0, 65535).astype(np.uint16))
    replay[f'w{h}'] = b64(np.clip(np.round(w * 100), 0, 65535).astype(np.uint16))
    replay[f'r{h}'] = b64(r.astype('<f4'))
    replay['thr'][str(h)] = MET[str(h)]['threshold']
    print('replay h', h, len(issues), 'issues')
# 实际值：目标时段 t = issue + h - 1，按 issue 下标存 7 月 21 日起每个时段
ap = P[:, I0:].T; aw = W[:, I0:].T
replay['ap'] = b64(np.clip(np.round(ap), 0, 65535).astype(np.uint16))
replay['aw'] = b64(np.where(np.isfinite(aw), np.round(aw * 100), -1).astype(np.int16))

# ---------- 2. 天气驱动的实时模型：三种天气情景
LM = ROOT / 'online' / 'models' / 'live'
LTAU = np.load(LM / 'tau.npy'); LMET = json.loads((LM / 'metrics.json').read_text())
def lmodels(h):
    out = []
    for n, cls in [('pickup', XGBRegressor), ('wait', XGBRegressor), ('risk', XGBClassifier)]:
        m = cls(); m.load_model(LM / f'{n}_{h}.json'); out.append(m)
    return out
SCEN = [('晴', dict(temperature_2m=29.0, precipitation=0.0, rain=0.0, wind_speed_10m=9.0, weather_code=1)),
        ('小雨', dict(temperature_2m=25.0, precipitation=0.8, rain=0.8, wind_speed_10m=13.0, weather_code=61)),
        ('大雨', dict(temperature_2m=23.0, precipitation=6.0, rain=6.0, wind_speed_10m=20.0, weather_code=65))]
COLS = ['temperature_2m', 'precipitation', 'rain', 'wind_speed_10m', 'weather_code']
DAYS = [('工作日（周三）', 2), ('周末（周六）', 5)]
live = {'scen': [s for s, _ in SCEN], 'scen_w': [w for _, w in SCEN], 'days': [d for d, _ in DAYS], 'thr': {}, 'metrics': LMET,
        'tau': [None if not np.isfinite(t) else round(float(t), 2) for t in LTAU]}
for h in (1, 2):
    a, b, c = lmodels(h)
    rows = []
    for _, wx in SCEN:
        for _, dow in DAYS:
            for slot in range(48):
                rows.append(np.column_stack([IDS, np.full(Z, slot), np.full(Z, dow), np.full(Z, int(dow >= 5)), LTAU,
                                             *[np.full(Z, wx[k]) for k in COLS]]))
    X = np.concatenate(rows).astype('float32')
    live[f'p{h}'] = b64(np.clip(np.round(np.maximum(a.predict(X), 0) * 10), 0, 65535).astype(np.uint16))
    live[f'w{h}'] = b64(np.clip(np.round(np.maximum(b.predict(X), 0) * 100), 0, 65535).astype(np.uint16))
    live[f'r{h}'] = b64(c.predict_proba(X)[:, 1].astype('<f4'))
    live['thr'][str(h)] = LMET[str(h)]['threshold']
    print('live h', h, X.shape)

# ---------- 3. 分区与地图
raw = json.loads((DATA / 'zone_map.json').read_text(encoding='utf-8'))
pts = [q for z in raw for part in z['parts'] for q in part]
x0, x1 = min(q[0] for q in pts), max(q[0] for q in pts); y0, y1 = min(q[1] for q in pts), max(q[1] for q in pts)
Wd = 600.0; sc = Wd / (x1 - x0); Hd = (y1 - y0) * sc
def path(parts):
    out = []
    for part in parts:
        seq, last = [], None
        for x, y in part:
            q = (round((x - x0) * sc, 1), round((y1 - y) * sc, 1))
            if last is None or abs(q[0] - last[0]) + abs(q[1] - last[1]) >= 0.6:
                seq.append(q); last = q
        if len(seq) >= 3: out.append('M' + 'L'.join(f'{u:g} {v:g}' for u, v in seq) + 'Z')
    return ''.join(out)
out = {'zones': ZONES, 'map': [{'id': z['zone_id'], 'd': path(z['parts'])} for z in raw], 'vb': f'0 0 {Wd:.0f} {Hd:.0f}',
       'replay': replay, 'live': live}

# ---------- 4. 生成演示页（模板 template.html）
DEF_ISSUE = 5 * 48 + 45            # 7 月 26 日（周六）22:30 发布：深夜长等待开始出现
tpl = (Path(__file__).resolve().parent / 'template.html').read_text(encoding='utf-8')
html = tpl.replace('__DATA__', json.dumps(out, ensure_ascii=False, separators=(',', ':'))).replace('__VB__', out['vb']).replace('__DEFISSUE__', str(DEF_ISSUE))
page = Path(__file__).resolve().parent / '网约车长等待预警_演示.html'
page.write_text(html, encoding='utf-8')
print('written', page, page.stat().st_size // 1024, 'KB')
