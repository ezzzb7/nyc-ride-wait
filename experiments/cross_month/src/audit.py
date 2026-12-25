import json
import numpy as np
import pandas as pd
from train import DATA, METHODS, OUT, TRAIN_END, features


def verify():
    june = pd.read_parquet(OUT/'panel.parquet')
    standards = june.loc[june.tick < TRAIN_END-5].groupby('zone').wait.quantile(.9)
    names = pd.read_csv(DATA/'taxi_zone_lookup.csv').set_index('LocationID')
    zones = names.loc[standards.index,['Borough','Zone']].copy()
    zones['june_wait_p90'] = standards
    zones.to_csv(OUT/'zones.csv')
    grid = pd.read_csv(OUT/'validation_sweep.csv')
    chosen = grid.loc[grid.groupby(['horizon','method']).validation_f1.idxmax()].set_index(['horizon','method'])
    budget = pd.read_csv(OUT/'topk.csv').set_index(['horizon','method','budget'])
    audits = []
    for prefix,lower,expected in [('',1200,4720),('sep_',336,22000)]:
        panel = pd.read_parquet(OUT/(prefix+'panel.parquet'))
        assert len(panel) == 28800 and not panel.duplicated(['tick','zone']).any()
        assert set(panel.zone) == set(standards.index)
        assert panel.time.dt.weekday.eq(panel.weekday).all()
        assert panel.wait.notna().equals(panel['count'].ge(5))
        table = pd.read_csv(OUT/(prefix+'predictions.csv'),parse_dates=['time','issue'])
        assert not table.duplicated(['zone','tick','horizon']).any()
        scores = pd.read_csv(OUT/(prefix+'warnings.csv')).set_index(['horizon','method'])
        for horizon in [30,60]:
            sample = table.loc[table.horizon == horizon]
            assert len(sample) == expected
            assert sample.tick.min() == lower and sample.tick.max() == 1435
            assert sample.time.sub(sample.issue).eq(pd.Timedelta(minutes=horizon-30)).all()
            assert np.allclose(sample.tau,sample.zone.map(standards))
            valid = sample.wait.notna()
            actual = sample.wait.ge(sample.tau)
            assert sample.truth.notna().equals(valid)
            assert actual[valid].eq(sample.truth[valid]).all()
            ticks = panel.tick.between(lower,1435)
            frame = features(panel,horizon//30)
            latest = panel.groupby('zone')['observed'].shift(horizon//30)
            assert frame.loc[ticks,'observed_'+str(horizon//30)].equals(latest[ticks])
            cutoff = lower+10
            masked = panel.copy()
            masked.loc[panel.tick>=cutoff,['observed','pickup','arrival','wait']] = np.nan
            focus = panel.tick.eq(cutoff+horizon//30-1)
            assert features(masked,horizon//30)[focus].equals(frame[focus])
            for method in METHODS:
                row = scores.loc[horizon,method]
                assert row.threshold == chosen.loc[(horizon,method),'threshold']
                alarms = sample[method+'_alarm'].eq(1)
                assert alarms.equals(sample[method+'_score'].ge(row.threshold))
                assert (row.tp,row.fp,row.fn) == ((valid&actual&alarms).sum(),(valid&~actual&alarms).sum(),(valid&actual&~alarms).sum())
                assert np.isclose(row.f1,2*row.tp/(2*row.tp+row.fp+row.fn))
                ordered = sample.sort_values([method+'_score','zone'],ascending=[False,True])
                for limit in ([3] if prefix else [1,3,5]):
                    top = ordered.groupby('tick').head(limit)
                    assert len(top) == limit*expected//20
                    predicted_hits = row.top3_hits if prefix else budget.loc[(horizon,method,limit),'hits']
                    assert top.truth.sum() == predicted_hits
            audits.append(dict(month=9 if prefix else 6,window_end=horizon,rows=len(sample),valid=int(valid.sum()),
                positive=int(actual.sum()),thresholds_fixed=True,masked_future_test=True))
    (OUT/'audit.json').write_text(json.dumps(audits,indent=2))
    print(audits)


if __name__ == '__main__':
    verify()
