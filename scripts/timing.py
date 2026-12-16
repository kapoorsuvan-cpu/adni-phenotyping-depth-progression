"""Assess availability at the first MCI assessment using observed collection dates."""
import run_final_analysis as c
from run_domain_checks import out,estimate,models,contrasts
import pandas as pd
import numpy as np
def main():
    co,_=c.build_cohort(c.diagnosis_backbone())
    d,_=c.build_analysis_data(co)
    g,s=c.feature_sets(d)
    full=list(s.values())[-1];clinical=full[:26]
    z=d.copy()
    for name,prefix,field in [
        ('GDSCALE','gds','VISDATE'),('MMSE','mmse','VISDATE'),('MOCA','moca','VISDATE'),
        ('CDR','cdr','VISDATE'),('FAQ','faq','VISDATE'),('ADAS','adas','VISDATE'),
        ('NEUROBAT','neuro','VISDATE'),('UWNPSYCHSUM','comp','EXAMDATE'),
        ('UCSFFSX7','mri','EXAMDATE'),('UCBERKELEY_AMY_6MM','amyloid_pet','SCANDATE'),
        ('UGOTPTAU181','plasma','EXAMDATE'),('UPENNBIOMK_MASTER','csf_legacy','DRAWDTE'),
        ('UPENNBIOMK_ROCHE_ELECSYS','csf_roche','EXAMDATE')]:
        raw=c.load(name)
        raw['_month']=raw['VISCODE2' if 'VISCODE2' in raw else 'VISCODE'].map(c.visit_month)
        keys=['RID','_month']
        idx=pd.MultiIndex.from_frame(d[['RID','index_month']])
        cols=[v for v in full if v.startswith(prefix+'__')]
        fields=[v.split('__')[1] for v in cols if v.split('__')[1] in raw]
        raw=raw.dropna(subset=keys).assign(q=raw[fields].notna().sum(axis=1)).sort_values(keys+['q'],ascending=[1,1,0],kind='stable')
        for col in cols:
            f=col.split('__')[1]
            x=raw.dropna(subset=[f]) if prefix=='neuro' else raw
            pick=x.drop_duplicates(keys).set_index(keys).reindex(idx).reset_index(drop=True)
            if f in fields:np.testing.assert_allclose(pd.to_numeric(pick[f],errors='coerce'),d[col],equal_nan=True)
            days=(pd.to_datetime(pick[field],errors='coerce')-d.index_exam_date).dt.days
            z.loc[~days.between(-90,0),col]=np.nan
    sets={'clinical':clinical,'all':full,'MRI':clinical+g['mri'],'PET':clinical+['amyloid_pet__AMYLOID_STATUS']}
    estimate('Date through index',z,sets,{k:(k,'clinical') for k in ['all','MRI','PET']})
    pd.DataFrame(models).to_csv(out/'S20_timing.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'S21_timing_changes.csv',index=False)
    pd.DataFrame([dict(scenario='through index',**z[full].count().to_dict())]).to_csv(out/'S22_timing_coverage.csv',index=False)
if __name__=='__main__':main()
