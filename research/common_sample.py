import os, pandas as pd, json
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 相对路径均以 research/ 为准
w=pd.read_parquet('outputs_final/predictions_wait.parquet')
out={}
for sp in ['exploratory_test','final_test']:
 for h in (1,2):
  x=w[(w.split==sp)&(w.horizon==h)]
  c=[k for k in ['wait_B0','wait_B1','wait_B2','wait_M0','wait_M1'] if k in x]
  y=x.dropna(subset=c+['actual_wait_min'])
  out[f'{sp}_h{h}']=dict(n=len(y),**{k:round(float((y[k]-y.actual_wait_min).abs().mean()),3) for k in c})
print(list(w.columns)); print(json.dumps(out,indent=0))
json.dump(out,open('outputs_final/common_sample.json','w'),indent=1)
