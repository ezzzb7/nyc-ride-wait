from pathlib import Path
import json, numpy as np
from xgboost import XGBRegressor,XGBClassifier
ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'data'; MODELS=ROOT/'models'/'replay'
HISTORY=DATA/'history_2025-07.npz'   # 由 scripts/build_history.py 生成
ZONES=json.loads((ROOT/'zones.json').read_text(encoding='utf-8'))
IDS=np.array([z['id'] for z in ZONES]); TAU=np.array([z['tau'] for z in ZONES])
START=np.datetime64('2025-07-01T00:00')
LAGS=(1,2,3,48,336)
def features(history, issue, h, origin=START):
    # issue is first unobserved half-hour; h=1 targets issue, h=2 targets issue+1.
    if h not in (1,2) or issue<336 or history.shape!=(len(IDS),issue): raise ValueError('需要截至发布时刻的至少7天完整上车量历史')
    if not np.isfinite(history).all() or (history<0).any(): raise ValueError('上车量必须非负且完整')
    target=origin+np.timedelta64(30*(issue+h-1),'m'); day=target.astype('datetime64[D]'); slot=int((target-day)/np.timedelta64(30,'m')); dow=int((day.astype(int)+3)%7)
    return np.column_stack([IDS, np.full(len(IDS),slot),np.full(len(IDS),dow),TAU,*[history[:,issue-k] for k in LAGS],history[:,-3:].mean(1),history[:,-6:].mean(1)]).astype('float32')
def load_models(h):
    models=[]
    for name,cls in [('pickup',XGBRegressor),('wait',XGBRegressor),('risk',XGBClassifier)]:
        m=cls();m.load_model(MODELS/f'{name}_{h}.json');models.append(m)
    return models
def predict(history,issue,h,origin=START):
    x=features(history,issue,h,origin); a,b,c=load_models(h); threshold=json.loads((MODELS/'metrics.json').read_text())[str(h)]['threshold']; p=np.maximum(a.predict(x),0); w=np.maximum(b.predict(x),0); r=c.predict_proba(x)[:,1]
    return [dict(**z,pickup=float(p[i]),wait=float(w[i]),risk=float(r[i]),alert=bool(r[i]>=threshold)) for i,z in enumerate(ZONES)]
