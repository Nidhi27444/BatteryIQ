import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

FEATURES=['cycle','voltage_v','current_a','temperature_c','resistance_mohm']
REQUIRED=['cell_id','nominal_ah','capacity_ah']+FEATURES

def prepare(raw):
    missing=set(REQUIRED)-set(raw.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    d=raw[REQUIRED].copy()
    for col in REQUIRED[1:]: d[col]=pd.to_numeric(d[col],errors='coerce')
    d=d.replace([np.inf,-np.inf],np.nan).dropna()
    d=d[(d.nominal_ah>0)&(d.capacity_ah>=0)&(d.cycle>=1)&(d.resistance_mohm>=0)&(d.voltage_v>0)]
    d=d.drop_duplicates(['cell_id','cycle']).sort_values(['cell_id','cycle']).reset_index(drop=True)
    if d.empty: raise ValueError('No valid rows remain')
    d['soh_pct']=100*d.capacity_ah/d.nominal_ah
    return d

def anomalies(d):
    d=d.copy()
    cols=['voltage_v','current_a','temperature_c','resistance_mohm']
    # Fit on earlier cycles only; flags are exploratory, not safety alarms.
    cutoff=d.cycle.quantile(.6)
    baseline=d[d.cycle<=cutoff]
    if len(baseline)<10: raise ValueError('Need at least 10 baseline rows')
    model=IsolationForest(contamination=.03,random_state=42,n_estimators=100).fit(baseline[cols])
    d['anomaly_score']=-model.decision_function(d[cols])
    d['anomaly']=model.predict(d[cols])==-1
    return d

def evaluate(d):
    if d.cell_id.nunique()<3: raise ValueError('Need at least three cells for grouped evaluation')
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(d,groups=d.cell_id))
    train,test=d.iloc[tr],d.iloc[te].copy()
    model=RandomForestRegressor(n_estimators=80,min_samples_leaf=5,random_state=42,n_jobs=-1).fit(train[FEATURES],train.soh_pct)
    test['predicted_soh']=model.predict(test[FEATURES])
    baseline=np.full(len(test),train.soh_pct.mean())
    return test,dict(mae=mean_absolute_error(test.soh_pct,test.predicted_soh),rmse=mean_squared_error(test.soh_pct,test.predicted_soh)**.5,baseline_mae=mean_absolute_error(test.soh_pct,baseline),train_cells=train.cell_id.nunique(),test_cells=test.cell_id.nunique())

def estimate_rul(d, threshold=80):
    rows=[]
    for cell,g in d.groupby('cell_id'):
        g=g.sort_values('cycle'); last=g.iloc[-1]; recent=g.tail(100)
        slope,intercept=np.polyfit(recent.cycle,recent.soh_pct,1) if len(recent)>=20 else (np.nan,np.nan)
        crossing=(threshold-intercept)/slope if slope<0 else np.nan
        rul=0 if last.soh_pct<=threshold else max(0,crossing-last.cycle) if np.isfinite(crossing) else np.nan
        rows.append(dict(cell_id=cell,last_cycle=last.cycle,latest_soh=last.soh_pct,estimated_cycles_remaining=rul))
    return pd.DataFrame(rows)
