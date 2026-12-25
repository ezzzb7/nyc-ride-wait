from pathlib import Path
import json,numpy as np,pandas as pd
from xgboost import XGBRegressor,XGBClassifier
from sklearn.metrics import mean_absolute_error,f1_score
ROOT=Path(__file__).resolve().parent; DATA=ROOT.parent/'data'; OUT=ROOT/'models'/'live'; OUT.mkdir(parents=True,exist_ok=True)
D=np.load(DATA/'history_2025-07.npz'); P,W=D['pickup'],D['wait']; ids=np.array([z['id'] for z in json.loads((ROOT/'zones.json').read_text())]); tau=np.nanquantile(W[:,:960],.9,axis=1)
weather=pd.DataFrame(json.loads((DATA/'weather_nyc_2025.json').read_text())['hourly']);weather['time']=pd.to_datetime(weather['time']);weather=weather.set_index('time'); cols=['temperature_2m','precipitation','rain','wind_speed_10m','weather_code']; times=pd.date_range('2025-07-01',periods=P.shape[1],freq='30min')
metrics={}
for h in (1,2):
 def dataset(lo,hi):
  xx=[]
  for t in times[lo:hi]:
   v=weather.loc[(t-pd.Timedelta(minutes=30*h)).floor('h')-pd.Timedelta(hours=1),cols].to_numpy(float)
   xx.append(np.column_stack([ids,np.full(len(ids),t.hour*2+t.minute//30),np.full(len(ids),t.dayofweek),np.full(len(ids),int(t.dayofweek>=5)),tau,*[np.full(len(ids),a) for a in v]]))
  return np.concatenate(xx).astype('float32'),P[:,lo:hi].T.ravel(),W[:,lo:hi].T.ravel(),np.tile(tau,hi-lo)
 x,p,w,t=dataset(4,960);v,vp,vw,vt=dataset(960,1200);q,qp,qw,qt=dataset(1200,len(times));g=np.isfinite(w)&np.isfinite(t);vg=np.isfinite(vw)&np.isfinite(vt);qg=np.isfinite(qw)&np.isfinite(qt);pg=np.isfinite(p);qpg=np.isfinite(qp)
 kw=dict(n_estimators=150,max_depth=6,learning_rate=.08,n_jobs=4,random_state=42)
 a=XGBRegressor(**kw).fit(x[pg],p[pg]);b=XGBRegressor(**kw).fit(x[g],w[g]);c=XGBClassifier(**kw).fit(x[g],(w[g]>=t[g]).astype(int));prob=c.predict_proba(v[vg])[:,1];cut=float(max(np.linspace(.05,.95,91),key=lambda k:f1_score(vw[vg]>=vt[vg],prob>=k,zero_division=0)))
 metrics[str(h)]=dict(pickup_mae=float(mean_absolute_error(qp[qpg],np.maximum(a.predict(q[qpg]),0))),wait_mae=float(mean_absolute_error(qw[qg],np.maximum(b.predict(q[qg]),0))),f1=float(f1_score(qw[qg]>=qt[qg],c.predict_proba(q[qg])[:,1]>=cut,zero_division=0)),threshold=cut)
 for name,m in [('pickup',a),('wait',b),('risk',c)]:m.save_model(OUT/f'{name}_{h}.json')
np.save(OUT/'tau.npy',tau);(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2));print(metrics)
