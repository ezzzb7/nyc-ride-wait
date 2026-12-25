import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from train import DATA, MODELS, OUT, SLOTS, TRAIN_END, METHODS, aggregate, build, evaluate, features


def compare(panel, june):
    learning = june.loc[june.tick < TRAIN_END - 5]
    threshold = learning.groupby('zone').wait.quantile(.9)
    keys = ['zone','weekday','slot']
    base = learning.groupby(keys)[['pickup','wait']].mean()
    mean = panel[keys].join(base,on=keys).fillna(learning[['pickup','wait']].mean())
    panel['tau'] = panel.zone.map(threshold)
    valid = panel.tick.between(336,SLOTS-5)
    previous = panel.groupby('zone').wait.shift(1)
    actual = panel.wait.ge(panel.tau)
    cuts = pd.read_csv(OUT/'warnings.csv').set_index(['horizon','method']).threshold
    summary, output, regression = [], [], []
    for ahead in [1,2]:
        inputs = features(panel,ahead)
        horizon = ahead * 30
        frame = panel.loc[valid,['zone','tick','time','pickup','wait','count','tau']].copy()
        frame['horizon'] = horizon
        frame['issue'] = frame.time - pd.Timedelta(minutes=horizon-30)
        frame['truth'] = actual[valid].where(frame.wait.notna()).astype('Int64')
        frame['new'] = (actual & previous.lt(panel.tau))[valid]
        frame['ongoing'] = (actual & previous.ge(panel.tau))[valid]
        for field in ['pickup','wait','flow','full']:
            classifier = field in ['flow','full']
            model = XGBClassifier() if classifier else XGBRegressor()
            model.load_model(MODELS/f'{field}{ahead}.json')
            matrix = inputs.loc[valid,model.get_booster().feature_names]
            if classifier:
                frame[field+'_score'] = model.predict_proba(matrix)[:,1]
                continue
            frame['pred_'+field] = model.predict(matrix)
            recent = 'observed' if field == 'wait' else 'pickup'
            comparisons = pd.DataFrame({'model':frame['pred_'+field],'history':mean.loc[valid,field],
                'week':panel.groupby('zone')[field].shift(336)[valid],'recent':inputs.loc[valid,f'{recent}_{ahead}']})
            common = comparisons.notna().all(axis=1) & frame[field].notna()
            errors = comparisons.loc[common].sub(frame.loc[common,field],axis=0).abs().mean()
            regression.append(dict(horizon=horizon,target=field,n=int(common.sum()),**errors.to_dict()))
        frame['historical_score'] = mean.loc[valid,'wait'] - frame.tau
        frame['reg_score'] = frame.pred_wait - frame.tau
        available = frame.truth.notna()
        for method in METHODS:
            cut = float(cuts.loc[horizon,method])
            alarm = frame[method+'_score'].ge(cut)
            frame[method+'_alarm'] = alarm.astype(int)
            row = evaluate(frame.truth[available].eq(1),alarm[available])
            chosen = frame.sort_values(['tick',method+'_score','zone'],ascending=[True,False,True]).groupby('tick').head(3)
            row.update(horizon=horizon,method=method,threshold=cut,start_n=int(frame.new.sum()),
                start_hits=int((frame.new & alarm).sum()),ongoing_n=int(frame.ongoing.sum()),
                ongoing_hits=int((frame.ongoing & alarm).sum()),top3_n=len(chosen),
                top3_hits=int(chosen.truth.sum()),top3_new=int(chosen.new.sum()),unknown=int(chosen.truth.isna().sum()))
            summary.append(row)
        output.append(frame)
    pd.concat(output).to_csv(OUT/'sep_predictions.csv',index=False)
    for name,rows in [('sep_warnings',summary),('sep_regression',regression)]:
        table = pd.DataFrame(rows)
        table.to_csv(OUT/(name+'.csv'),index=False)
        print(table.round(4).to_string(index=False))
    source = json.loads((OUT/'sep_source.json').read_text())
    transfer = dict(scores=summary,regression=regression,source=source)
    (OUT/'transfer.json').write_text(json.dumps(transfer,allow_nan=False))
    build()


if __name__ == '__main__':
    june = pd.read_parquet(OUT/'panel.parquet')
    fixed = june.zone.unique()
    if '--reuse' in sys.argv:
        september = pd.read_parquet(OUT/'sep_panel.parquet')
    else:
        path = Path(sys.argv[1]) if len(sys.argv)>1 else DATA/'september.parquet'
        september = aggregate(path, pd.Timestamp('2025-09-01'),fixed,'sep_')
    assert np.array_equal(fixed,september.zone.unique())
    assert september.time.min() == pd.Timestamp('2025-09-01')
    compare(september,june)
