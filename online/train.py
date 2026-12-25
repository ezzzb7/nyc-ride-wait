from engine import *
from sklearn.metrics import mean_absolute_error,f1_score,precision_score,recall_score
D=np.load(HISTORY); P,W=D['pickup'],D['wait']; metrics={}
for h in (1,2):
    def dataset(lo,hi):
        ts=range(lo,hi); X=np.concatenate([features(P[:,:t-h+1],t-h+1,h) for t in ts]); return X,P[:,lo:hi].T.ravel(),W[:,lo:hi].T.ravel(),np.tile(TAU,hi-lo)
    x,p,w,tau=dataset(337,14*48); v,vp,vw,vt=dataset(14*48,20*48); q,qp,qw,qt=dataset(20*48,31*48)
    good=np.isfinite(w); vg=np.isfinite(vw); qg=np.isfinite(qw)
    kw=dict(n_estimators=100,max_depth=5,learning_rate=.1,n_jobs=4,random_state=42)
    a=XGBRegressor(**kw).fit(x,p); b=XGBRegressor(**kw).fit(x[good],w[good]); c=XGBClassifier(**kw).fit(x[good],(w[good]>=tau[good]).astype(int))
    vs=c.predict_proba(v[vg])[:,1]; vy=vw[vg]>=vt[vg]; threshold=float(max(np.linspace(.05,.95,91),key=lambda k:f1_score(vy,vs>=k,zero_division=0))); score=c.predict_proba(q[qg])[:,1]; y=qw[qg]>=qt[qg]; alert=score>=threshold
    metrics[str(h)]=dict(threshold=threshold,pickup_mae=float(mean_absolute_error(qp,np.maximum(a.predict(q),0))),wait_mae=float(mean_absolute_error(qw[qg],np.maximum(b.predict(q[qg]),0))),f1=float(f1_score(y,alert)),precision=float(precision_score(y,alert,zero_division=0)),recall=float(recall_score(y,alert,zero_division=0)),test_wait_n=int(qg.sum()))
    for name,m in [('pickup',a),('wait',b),('risk',c)]:m.save_model(MODELS/f'{name}_{h}.json')
(MODELS/'metrics.json').write_text(json.dumps(metrics,indent=2));print(metrics)
