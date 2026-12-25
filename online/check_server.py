"""逐个检查在线服务的接口。先在另一个终端运行 python online/app.py，再运行 python online/check_server.py。"""
import json, urllib.request
B = 'http://127.0.0.1:8000'
def get(u, timeout=20):
    with urllib.request.urlopen(B + u, timeout=timeout) as r: return r.status, r.read()
for u in ['/', '/api/zones', '/api/map', '/api/metrics', '/report', '/api/actual?issue=1245&h=1']:
    s, b = get(u); print(f'{u:32s} {s} {len(b):>9,} bytes')
req = urllib.request.Request(B + '/api/predict', data=json.dumps({'issue': 1245, 'h': 1}).encode(), headers={'Content-Type': 'application/json'})
j = json.load(urllib.request.urlopen(req))
print('predict  issue', j['issue'], 'target', j['target'], 'zones', len(j['rows']), 'alerts', sum(r['alert'] for r in j['rows']))
try:
    s, b = get('/api/live?h=1', timeout=60); l = json.loads(b)
    print('live     target', l['target'], 'weather', l['weather'], 'alerts', l['alert_count'])
except Exception as e:
    print('live     失败（需要联网访问 Open-Meteo）:', e)
