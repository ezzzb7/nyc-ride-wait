"""在线预测服务（FastAPI）。

运行：python online/app.py，然后打开 http://127.0.0.1:8000
  /api/live     天气驱动的实时预测（读取纽约当前天气，不需要本地数据）
  /api/predict  历史在线验证：在 2025 年 7 月某个发布时刻现场推理（需要 data/history_2025-07.npz）
  /api/actual   揭晓该发布时刻对应的实际值
  /docs         接口文档
"""
from engine import *
from fastapi import FastAPI, Body
from fastapi.responses import JSONResponse, FileResponse

app = FastAPI(title='网约车长等待预警')
P = W = None
if HISTORY.exists():
    _D = np.load(HISTORY); P, W = _D['pickup'], _D['wait']
NO_HISTORY = '缺少 data/history_2025-07.npz：请先运行 python scripts/download_data.py --online'


def jsonify(*args, **kwargs):
    return JSONResponse(args[0] if args else kwargs)


@app.get('/')
def home():
    return FileResponse(ROOT / 'index.html')


@app.post('/api/predict')
def api(a: dict = Body(...)):
    try:
        h = int(a['h']); mode = a.get('mode', 'replay')
        if mode == 'replay':
            if P is None:
                return JSONResponse(dict(error=NO_HISTORY), status_code=503)
            issue = int(a['issue']); assert 20 * 48 <= issue <= P.shape[1], '请选择7月21日之后的发布时刻'
            origin = START; history = P[:, :issue]
        else:
            origin = np.datetime64(a['origin'], 'm'); history = np.asarray(a['pickup'], dtype=float); issue = history.shape[1]
            assert a['zone_ids'] == IDS.tolist(), '区域顺序不匹配'
            assert int(origin.astype(int)) % 30 == 0, '起点须对齐半小时'
        rows = predict(history, issue, h, origin)
        return jsonify(mode=mode, issue=str(origin + np.timedelta64(30 * issue, 'm')),
                       target=str(origin + np.timedelta64(30 * (issue + h - 1), 'm')), rows=rows)
    except Exception as e:
        return JSONResponse(dict(error=str(e)), status_code=400)


@app.get('/api/zones')
def zones():
    return jsonify(IDS.tolist())


@app.get('/api/actual')
def actual(issue: int, h: int):
    if P is None:
        return JSONResponse(dict(error=NO_HISTORY), status_code=503)
    t = issue + h - 1
    if h not in (1, 2) or not 960 <= issue or not 0 <= t < P.shape[1]:
        return JSONResponse(dict(error='无可揭晓结果'), status_code=400)
    return jsonify([dict(id=int(i), pickup=float(P[j, t]), wait=float(W[j, t]) if np.isfinite(W[j, t]) else None)
                    for j, i in enumerate(IDS)])


from live_engine import predict_live  # noqa: E402


@app.get('/api/live')
def live(h: int = 1):
    if h not in (1, 2):
        return JSONResponse({'error': 'Invalid horizon'}, status_code=400)
    try:
        return jsonify(predict_live(h))
    except Exception as e:
        return JSONResponse({'error': str(e)}, status_code=503)


@app.get('/api/map')
def zone_map():
    f = DATA / 'zone_map.json'
    if not f.exists():
        return JSONResponse(dict(error='缺少 data/zone_map.json：请先运行 python scripts/download_data.py --meta'), status_code=503)
    return FileResponse(f, media_type='application/json')


@app.get('/api/metrics')
def metrics():
    return jsonify(replay=json.loads((MODELS / 'metrics.json').read_text()),
                   live=json.loads((ROOT / 'models' / 'live' / 'metrics.json').read_text()))


@app.get('/report')
def report():
    return FileResponse(ROOT.parent / 'docs' / '项目报告.md', media_type='text/plain; charset=utf-8')


if __name__ == '__main__':
    __import__('uvicorn').run(app, host='127.0.0.1', port=8000)
