import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
import shapefile
from sklearn.metrics import average_precision_score, f1_score
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'results'
MODELS = ROOT / 'models'
START = pd.Timestamp('2025-06-01')
SLOTS = 30 * 48
TRAIN_END, VALID_END = 20 * 48, 25 * 48
METHODS = ['historical', 'reg', 'flow', 'full']
OPTIONS = dict(n_estimators=150, max_depth=5, n_jobs=4, random_state=42)


def aggregate(path=DATA / 'june.parquet', start=START, fixed_zones=None, prefix=''):
    assert start.days_in_month == 30
    source = parquet.ParquetFile(path)
    cols = ['request_datetime', 'pickup_datetime', 'dropoff_datetime', 'PULocationID', 'DOLocationID']
    totals = np.zeros((6, 266 * SLOTS))
    invalid = 0
    for batch in source.iter_batches(batch_size=250000, columns=cols):
        frame = batch.to_pandas()
        wait = (frame.pickup_datetime - frame.request_datetime).dt.total_seconds().to_numpy() / 60
        valid = (wait >= 0) & (wait <= 120)
        invalid += int((~valid).sum())
        for key, stamp, area in [(0, cols[1], cols[3]), (1, cols[2], cols[4]), (2, cols[0], cols[3])]:
            slots = ((frame[stamp] - start) // pd.Timedelta(minutes=30)).fillna(-1).to_numpy(dtype=int)
            zones = frame[area].fillna(-1).to_numpy(dtype=int)
            active = (slots >= 0) & (slots < SLOTS) & (zones >= 1) & (zones <= 263)
            index = zones * SLOTS + slots
            if key < 2:
                totals[key] += np.bincount(index[active], minlength=266 * SLOTS)
            if key != 1:
                mask = active & valid
                offset = 2 if key == 0 else 4
                totals[offset] += np.bincount(index[mask], minlength=266 * SLOTS)
                totals[offset + 1] += np.bincount(index[mask], weights=wait[mask], minlength=266 * SLOTS)
    array = totals.reshape(6, 266, SLOTS)
    ranked = np.array(fixed_zones) if fixed_zones is not None else np.argsort(-array[0, :, :TRAIN_END-1].sum(axis=1), kind='stable')[:20]
    selected = array[:, ranked, :].reshape(6, -1)
    panel = pd.DataFrame({'zone':np.repeat(ranked, SLOTS), 'tick':np.tile(np.arange(SLOTS), 20)})
    for pos, key in enumerate(['pickup','arrival','observed_count','observed_sum','count','wait_sum']):
        panel[key] = selected[pos]
    panel['observed'] = panel.observed_sum / panel.observed_count.replace(0, np.nan)
    panel['wait'] = panel.wait_sum / panel['count'].where(panel['count'] >= 5)
    panel['slot'] = panel.tick % 48
    panel['weekday'] = (panel.tick // 48 + start.weekday()) % 7
    panel['time'] = start + pd.to_timedelta(panel.tick * 30,unit='min')
    panel.to_parquet(OUT / (prefix+'panel.parquet'),index=False)
    audit = dict(rows=source.metadata.num_rows, invalid_wait=invalid, zones=ranked.tolist(),
                 sha256=hashlib.file_digest(path.open('rb'), 'sha256').hexdigest(),
                 source=f'https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_{start:%Y-%m}.parquet')
    (OUT / (prefix+'source.json')).write_text(json.dumps(audit,indent=2))
    print(audit, flush=True)
    return panel


def features(panel, ahead):
    frame = panel[['zone','slot','weekday']].copy()
    for field in ['pickup','arrival','observed']:
        for lag in [ahead,ahead+1,ahead+2,48,336]:
            frame[f'{field}_{lag}'] = panel.groupby('zone',sort=False)[field].shift(lag)
    return frame


def pack_model(model, key):
    filename = MODELS / (key + '.json')
    model.save_model(filename)
    learner = json.loads(filename.read_text())['learner']
    bias = float(learner['learner_model_param']['base_score'].strip('[]'))
    logistic = learner['objective']['name'] == 'binary:logistic'
    if logistic:
        bias = float(np.log(bias / (1 - bias)))
    trees = []
    for tree in learner['gradient_booster']['model']['trees']:
        nodes = []
        for pos, left in enumerate(tree['left_children']):
            value = tree['split_conditions'][pos]
            if left < 0:
                nodes.append(value)
            else:
                nodes.append([tree['split_indices'][pos],value,left,tree['right_children'][pos],tree['default_left'][pos]])
        trees.append(nodes)
    return dict(bias=bias,logistic=logistic,trees=trees,columns=learner['feature_names'])


def evaluate(truth, predicted):
    hits = int((truth & predicted).sum())
    alarms = int(predicted.sum())
    total = int(truth.sum())
    return dict(tp=hits,fp=alarms-hits,fn=total-hits,alerts=alarms,positive=total,n=len(truth),
                precision=hits/max(1,alarms),recall=hits/max(1,total),f1=2*hits/max(1,alarms+total))


def train(panel):
    model_data, scores, records, sensitivity, regression, daily = {}, [], [], [], [], []
    ticks = panel.tick
    learn = ticks < TRAIN_END - 5
    validate = (ticks >= TRAIN_END) & (ticks < VALID_END - 5)
    test = (ticks >= VALID_END) & (ticks < SLOTS - 4)
    threshold = panel[learn].groupby('zone').wait.quantile(.9)
    panel['tau'] = panel.zone.map(threshold)
    label = panel.wait.ge(panel.tau)
    previous = panel.groupby('zone').wait.shift(1)
    keys = ['zone','weekday','slot']
    known = panel[learn].groupby(keys)[['pickup','wait']].mean()
    mean = panel[keys].join(known,on=keys).fillna(panel[learn][['pickup','wait']].mean())
    for ahead in [1,2]:
        inputs = features(panel,ahead)
        check = validate & panel.wait.notna()
        valid = test & panel.wait.notna()
        rows = panel.loc[test,['zone','tick','time','pickup','wait','count','tau']].copy()
        rows['horizon'] = ahead*30
        rows['issue'] = rows.time - pd.Timedelta(minutes=(ahead-1)*30)
        rows['end'] = rows.time + pd.Timedelta(minutes=30)
        rows['truth'] = label.where(panel.wait.notna()).astype('Int64')
        rows['phase'] = np.select([~panel.wait.notna()[test],~label[test],previous[test].isna(),previous[test] < panel.tau[test]],
                                   ['unknown','normal','unknown_previous','start'],default='ongoing')
        for field in ['pickup','wait']:
            fit = learn & panel[field].notna()
            model = XGBRegressor(**OPTIONS).fit(inputs.loc[fit],panel.loc[fit,field])
            model_data[f'{field}{ahead}'] = pack_model(model,f'{field}{ahead}')
            estimate = pd.Series(model.predict(inputs),index=panel.index)
            rows['pred_'+field] = estimate
            recent = 'observed' if field == 'wait' else 'pickup'
            candidates = {'history':mean[field],'recent':inputs[f'{recent}_{ahead}'],
                          'week':panel.groupby('zone')[field].shift(336),'model':estimate}
            shared = test & panel[field].notna()
            for prediction in candidates.values():
                shared &= prediction.notna()
            for name,prediction in candidates.items():
                diff = prediction[shared] - panel[field][shared]
                regression.append(dict(horizon=ahead*30,target=field,method=name,n=len(diff),
                                       mae=diff.abs().mean(),rmse=np.sqrt((diff**2).mean())))
            if field == 'wait':
                raw = {'historical':mean.wait-panel.tau,'reg':estimate-panel.tau}
        rows['baseline_wait'] = mean.wait
        rows['baseline_pickup'] = mean.pickup
        fit = learn & panel.wait.notna()
        for name in ['flow','full']:
            subset = inputs if name == 'full' else inputs.filter(regex='^(?!observed_)')
            classifier = XGBClassifier(**OPTIONS).fit(subset.loc[fit],label[fit].astype(int))
            raw[name] = pd.Series(classifier.predict_proba(subset)[:,1],index=panel.index)
            model_data[f'{name}{ahead}'] = pack_model(classifier,f'{name}{ahead}')
        for name,values in raw.items():
            cutoffs = np.round(np.arange(.1,.91,.05),2) if name in ['flow','full'] else np.round(np.arange(-3,3.01,.05),2)
            curve = [f1_score(label[check],values[check]>=cut,zero_division=0) for cut in cutoffs]
            cutoff = float(cutoffs[np.argmax(curve)])
            alerts = values >= cutoff
            rows[name+'_score'] = values
            rows[name+'_alarm'] = alerts.astype(int)
            result = evaluate(label[valid],alerts[valid])
            result.update(method=name,horizon=ahead*30,threshold=cutoff,validation_f1=max(curve),
                          ap=average_precision_score(label[valid], values[valid]))
            for phase in ['start','ongoing']:
                subset = rows[rows.phase == phase]
                result[phase+'_hits'] = int(subset[name+'_alarm'].sum())
                result[phase+'_n'] = len(subset)
            for day, group in rows[rows.wait.notna()].groupby(rows.time.dt.day):
                daily.append(dict(day=int(day),method=name,horizon=ahead*30,**evaluate(group.truth.eq(1),group[name+'_alarm'].eq(1))))
            for cut,validation_score in zip(cutoffs,curve):
                sensitivity.append(dict(horizon=ahead*30,method=name,threshold=cut,validation_f1=validation_score))
            scores.append(result)
        records.append(rows)
    joined = pd.concat(records,ignore_index=True)
    joined.to_csv(OUT/'predictions.csv', index=False)
    ranking = []
    for horizon, sample in joined.groupby('horizon'):
        for method in METHODS:
            ordered = sample.sort_values(['tick',method+'_score','zone'],ascending=[True,False,True])
            for budget in [1,3,5]:
                focus = ordered.groupby('tick').head(budget)
                ranking.append(dict(horizon=int(horizon),method=method,budget=budget,
                    selected=len(focus), unknown=int(focus.truth.isna().sum()),
                    hits=int(focus.truth.sum()), starts=int(focus.phase.eq('start').sum()),
                    actual_starts=int(sample.phase.eq('start').sum()),positive=int(sample.truth.sum())))
    pd.DataFrame(ranking).to_csv(OUT/'topk.csv',index=False)
    for name,values in [('warnings',scores),('regression',regression),('validation_sweep',sensitivity),('daily',daily)]:
        pd.DataFrame(values).to_csv(OUT/(name+'.csv'),index=False)
    print(pd.DataFrame(regression).to_string(index=False))
    print(pd.DataFrame(scores).to_string(index=False))
    payload = dict(models=model_data, ranking=ranking, scores=scores, regression=regression, daily=daily,
                   source=json.loads((OUT/'source.json').read_text()),zones={})
    names = pd.read_csv(DATA/'taxi_zone_lookup.csv').set_index('LocationID')
    for zone,group in panel.groupby('zone'):
        baseline = mean.loc[group.index[VALID_END: SLOTS-4],['pickup','wait']]
        payload['zones'][str(zone)] = dict(name=names.loc[zone,'Zone'],borough=names.loc[zone,'Borough'],
                    tau=threshold[zone],history=json.loads(group[['pickup','arrival','observed']].to_json(orient='values',double_precision=15)),
                    base=baseline.to_numpy().tolist(),actual=json.loads(group.iloc[VALID_END:SLOTS-4][['pickup','wait','count']].to_json(orient='values')),
                    prev=group.iloc[VALID_END-1].wait)
    payload['map'] = geometry()
    (OUT/'payload.json').write_text(json.dumps(payload,separators=(',',':'),allow_nan=False))
    return joined


def geometry():
    paths = {}
    with shapefile.Reader(str(DATA/'taxi_zones.zip')) as reader:
        for record in reader.iterShapeRecords():
            zone = str(record.record.as_dict()['LocationID'])
            shape = record.shape
            bounds = list(shape.parts) + [len(shape.points)]
            parts = [[[round(east),-round(north)] for east,north in shape.points[left:right]] for left,right in zip(bounds,bounds[1:])]
            paths.setdefault(zone,[]).extend(parts)
    return paths


def build():
    template = (ROOT/'src/page.html').read_text()
    dataset = json.loads((OUT/'payload.json').read_text())
    transfer = OUT / 'transfer.json'
    if transfer.exists():
        dataset['transfer'] = json.loads(transfer.read_text())
    payload = json.dumps(dataset,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    engine = (ROOT/'src/infer.js').read_text()
    (ROOT/'01_纽约网约车预警演示.html').write_text(template.replace('__ENGINE__',engine).replace('__DATA__',payload))


if __name__ == '__main__':
    started = time.monotonic()
    if '--build' not in sys.argv:
        train(pd.read_parquet(OUT/'panel.parquet') if '--reuse' in sys.argv else aggregate())
    if (ROOT/'src/page.html').exists() and (ROOT/'src/infer.js').exists():
        build()
    print('耗时',round(time.monotonic()-started,2),'秒')
