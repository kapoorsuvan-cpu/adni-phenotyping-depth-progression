"""Simultaneous sensitivity bounds for five observed-panel contrasts."""
from run_domain_checks import out
import run_final_analysis as c
import numpy as np, pandas as pd
from scipy.stats import rankdata
def main():
    co,_=c.build_cohort(c.diagnosis_backbone())
    d,_=c.build_analysis_data(co)
    g,s=c.feature_sets(d)
    clinical=list(s.values())[5]
    panels={'PET status':['amyloid_pet__AMYLOID_STATUS'],'Plasma p-tau181':['plasma__PLASMAPTAU181'],
        'Legacy CSF':['csf_legacy__'+k for k in ['ABETA','TAU','PTAU']],
        'Roche CSF':['csf_roche__'+k for k in ['ABETA42','TAU','PTAU']],'MRI':g['mri']}
    rows=[]
    for name,cols in panels.items():
        frame=d.dropna(subset=cols)
        y=frame.y_convert_2yr.to_numpy()
        p,q=[c.nested_oof_classification(frame,x)[0] for x in [clinical,clinical+cols]]
        pos=np.flatnonzero(y);neg=np.flatnonzero(1-y)
        rng=np.random.default_rng(42)
        vals=[]
        for _ in range(200):
            ix=np.hstack([rng.choice(a,(100,len(a))) for a in (pos,neg)])
            z=rankdata(q[ix],axis=1)-rankdata(p[ix],axis=1)
            vals.extend(z[:,:len(pos)].mean(1)/len(neg))
        lo,hi=np.quantile(vals,[.005,.995])
        rows.append(dict(sample=name,delta=c.roc_auc_score(y,q)-c.roc_auc_score(y,p),low99=lo,high99=hi))
    pd.DataFrame(rows).to_csv(out/'S23_panels.csv',index=False)
if __name__=='__main__':main()
