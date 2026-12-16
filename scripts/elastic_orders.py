"""Repeat the four-domain order analysis and nine stages using elastic net."""
import pandas as pd
import numpy as np
from itertools import permutations
import run_final_analysis as c
import run_kitchen_sink_baseline as k
from run_domain_checks import out
from sklearn.metrics import roc_auc_score
if __name__=='__main__':
    co,_=c.build_cohort(c.diagnosis_backbone())
    d,_=c.build_analysis_data(co)
    g,s=c.feature_sets(d)
    base=list(s.values())[1];full=list(s.values())[-1]
    groups={'C':full[4:26],'M':g['mri'],'G':g['apoe'],'B':g['biomarkers']}
    key=lambda t: ''.join(a for a in groups if a in t) or 'base'
    vals={}
    def estimate(cols):
        features=tuple(cols)
        if features not in vals:
            scores,_=k.fit_nested_oof(d,cols,'elastic_net_logistic',*k.model_specs()['elastic_net_logistic'])
            vals[features]=roc_auc_score(d.y_convert_2yr,scores)
            print(len(cols),vals[features],flush=True)
        return vals[features]
    rows=[]
    for seq in permutations('CMGB'):
        row={'order':''.join(seq)}
        prev=estimate(base)
        for i,a in enumerate(seq,1):
            cols=[v for v in full if v in base+sum([groups[b] for b in seq[:i]],[])]
            now=estimate(cols)
            row['delta_'+a]=now-prev
            prev=now
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/'S18_elastic_orders.csv',index=False)
    pd.DataFrame([dict(stage=stage,auroc=estimate(cols)) for stage,cols in s.items()]).to_csv(out/'S19_elastic_stages.csv',index=False)
