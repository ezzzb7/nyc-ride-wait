from pathlib import Path
from datetime import datetime,timedelta,timezone
from zoneinfo import ZoneInfo
from urllib.request import urlopen
import json,numpy as np
from functools import lru_cache
from xgboost import XGBRegressor,XGBClassifier
ROOT=Path(__file__).resolve().parent; MODEL=ROOT/'models'/'live'; NY=ZoneInfo('America/New_York'); ZONES=json.loads((ROOT/'zones.json').read_text()); IDS=np.array([z['id'] for z in ZONES]); TAU=np.load(MODEL/'tau.npy'); METRICS=json.loads((MODEL/'metrics.json').read_text()); COLS=['temperature_2m','precipitation','rain','wind_speed_10m','weather_code']
def fetch_weather():
 now=datetime.now(NY); issue=now.replace(minute=now.minute//30*30,second=0,microsecond=0); observed=issue.replace(minute=0)-timedelta(hours=1)
 url='https://api.open-meteo.com/v1/forecast?latitude=40.7128&longitude=-74.0060&hourly='+','.join(COLS)+'&timezone=America%2FNew_York&past_days=1&forecast_days=1'
 with urlopen(url,timeout=30) as f: d=json.load(f)['hourly']
 key=observed.strftime('%Y-%m-%dT%H:%M'); i=d['time'].index(key); w={k:d[k][i] for k in COLS}; assert all(v is not None and np.isfinite(v) for v in w.values()); w['time']=key; return now,issue,w
@lru_cache(maxsize=2)
def models(h):
 out=[]
 for n,c in [('pickup',XGBRegressor),('wait',XGBRegressor),('risk',XGBClassifier)]:
  m=c();m.load_model(MODEL/f'{n}_{h}.json');out.append(m)
 return out
def predict_live(h=1):
 if h not in (1,2): raise ValueError('Invalid horizon')
 now,issue,w=fetch_weather(); target=(issue.astimezone(timezone.utc)+timedelta(minutes=30*h)).astimezone(NY); x=np.column_stack([IDS,np.full(len(IDS),target.hour*2+target.minute//30),np.full(len(IDS),target.weekday()),np.full(len(IDS),int(target.weekday()>=5)),TAU,*[np.full(len(IDS),w[k]) for k in COLS]]).astype('float32');a,b,c=models(h);p=np.maximum(a.predict(x),0);v=np.maximum(b.predict(x),0);r=c.predict_proba(x)[:,1]; rows=[dict(**{k:y for k,y in z.items() if k!='tau'},tau=float(TAU[i]) if np.isfinite(TAU[i]) else None,pickup=float(p[i]),wait=float(v[i]),risk=float(r[i]),alert=bool(np.isfinite(TAU[i]) and r[i]>=METRICS[str(h)]['threshold'])) for i,z in enumerate(ZONES)];return dict(mode='live_weather',generated_at=now.isoformat(),issue=issue.isoformat(),target=target.isoformat(),target_end=(target.astimezone(timezone.utc)+timedelta(minutes=30)).astimezone(NY).isoformat(),horizon=h*30,weather=w,regions=len(rows),total_pickup=round(float(p.sum())),mean_wait=float(v.mean()),alert_count=sum(z['alert'] for z in rows),predictions=rows,warning='July 2025 training data; no live trip observations.')
if __name__=='__main__': print(json.dumps({k:v for k,v in predict_live().items() if k!='predictions'},indent=2))
