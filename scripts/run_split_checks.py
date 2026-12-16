"""Check partition sensitivity of the clinical comparison and observed-panel estimates."""
import pandas as pd
from sklearn.metrics import roc_auc_score
import run_final_analysis as c
from run_domain_checks import out
def main():
    cohort,_=c.build_cohort(c.diagnosis_backbone())
    d,_=c.build_analysis_data(cohort)
    g,s=c.feature_sets(d)
    clinical=s['6 + Broad cognition']
    choices={'ADNI':[], 'PET status':['amyloid_pet__AMYLOID_STATUS'],
             'Plasma p-tau181':['plasma__PLASMAPTAU181'],
             'Legacy CSF':['csf_legacy__'+k for k in ['ABETA','TAU','PTAU']],
             'Roche CSF':['csf_roche__'+k for k in ['ABETA42','TAU','PTAU']],
             'MRI':g['mri']}
    base=pd.read_csv(out/'S11_contrasts.csv')
    rows=[]
    for label,cols in choices.items():
        frame=d.dropna(subset=cols) if cols else d
        augmented=clinical+cols if cols else s['9 + AD biomarkers']
        row=base[(base['sample']==label)&base.comparison.isin(['add observed measures','all versus clinical'])]
        assert len(row)==1 and len(frame)==row.n.iloc[0]
        rows.append(dict(sample=label,seed=42,delta=row.delta.iloc[0]))
        for seed in range(43,47):
            c.SEED=seed
            a,b=[roc_auc_score(frame.y_convert_2yr,c.nested_oof_classification(frame,features)[0]) for features in (clinical,augmented)]
            rows.append(dict(sample=label,seed=seed,delta=b-a))
        print(label,flush=True)
    results=pd.DataFrame(rows)
    results.to_csv(out/'S13_partitions.csv',index=False)
    print(results.groupby('sample').delta.agg(['min','median','max']))
if __name__=='__main__':
    main()
