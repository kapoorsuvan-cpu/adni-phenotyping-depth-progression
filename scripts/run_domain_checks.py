"""Exploratory robustness checks. Only aggregate outputs are written."""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import run_final_analysis as c

B = 3000
out = c.OUT / 'domain_checks'
out.mkdir(exist_ok=True, parents=True)
models, contrasts = [], []

def estimate(label, frame, sets, comparisons, test=None):
    y = frame.y_convert_2yr.to_numpy(int)
    assert frame.RID.is_unique
    if test is not None:
        assert set(frame.RID).isdisjoint(test.RID)
        y = test.y_convert_2yr.to_numpy(int)
    scores = {}
    for name, cols in sets.items():
        assert len(cols)==len(set(cols))
        if test is None:
            p,_ = c.nested_oof_classification(frame,cols)
        else:
            # Freeze the availability screen, transformations and tuning in ADNI1.
            cols = [f for f in cols if frame[f].count() >= 25]
            search=GridSearchCV(c.model_pipe(),{'model__C':c.C_GRID},
                cv=StratifiedKFold(4,shuffle=True,random_state=c.SEED),scoring='neg_log_loss',n_jobs=-1)
            search.fit(frame[cols],frame.y_convert_2yr.astype(int))
            p=search.predict_proba(test[cols])[:,1]
        assert np.isfinite(p).all()
        scores[name]=p
        models.append(dict(sample=label,model=name,n=len(y),events=y.sum(),features=len(cols),
            auroc=roc_auc_score(y,p),brier=np.mean((p-y)**2),mean_risk=p.mean(),event_rate=y.mean()))
    # Identical stratified participant resamples for every model and contrast within a sample.
    rng=np.random.default_rng(42)
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    draws={k:[] for k in scores}
    for start in range(0,B,100):
        ix=np.hstack([rng.choice(g,(100,len(g)),replace=True) for g in [neg,pos]])
        for k,p in scores.items():
            ranks=rankdata(p[ix],axis=1,method='average')
            draws[k].extend((ranks[:,len(neg):].mean(1)-(len(pos)+1)/2)/len(neg))
    for k,p in scores.items():
        draws[k]=np.asarray(draws[k])
        assert abs(draws[k].mean()-roc_auc_score(y,p))<0.01
    for title,terms in comparisons.items():
        weights=[1,-1,-1,1][:len(terms)]
        change=sum(w*roc_auc_score(y,scores[k]) for w,k in zip(weights,terms))
        samples=sum(w*draws[k] for w,k in zip(weights,terms))
        lo,hi=np.quantile(samples,[.025,.975])
        contrasts.append(dict(sample=label,n=len(y),events=y.sum(),comparison=title,
            expression=' '.join(('+' if w>0 else '-')+k for w,k in zip(weights,terms)),
            delta=change,lower95=lo,upper95=hi))
    print(label,len(y),y.sum(),flush=True)
    return scores

def main():
    dx=c.diagnosis_backbone()
    co,_=c.build_cohort(dx)
    d,_=c.build_analysis_data(co)
    g,s=c.feature_sets(d)
    base=s['2 + Depressive symptoms']
    clinical=s['6 + Broad cognition']
    full=s['9 + AD biomarkers']
    assert len(d)==1004 and len(full)==66 and len(clinical)==26
    groups={'C':clinical[len(base):],'M':g['mri'],'G':g['apoe'],'B':g['biomarkers']}
    def key(t): return ''.join(a for a in groups if a in t) or 'base'
    combos={key(t):[f for f in full if f in base+sum([groups[a] for a in t],[])]
        for size in range(5) for t in itertools.combinations(groups,size)}
    assert combos['CMGB']==full and combos['C']==clinical
    pairs={}
    for a in groups:
        minus=key(set(groups)-{a})
        pairs[a+' first']=(a,'base')
        pairs[a+' last']=('CMGB',minus)
        pairs[a+' first minus last']=(a,'base','CMGB',minus)
    pairs['all versus clinical']=('CMGB','C')
    pairs['clinical versus nonclinical domains']=('C','MGB')
    pairs['reverse B then G']=('GB','B')
    pairs['reverse B G then M']=('MGB','GB')
    # Added assays versus only their availability under the same clinical baseline.
    flags=['observed_'+f for f in g['biomarkers']]
    d[flags]=d[g['biomarkers']].notna().astype(int)
    combos['base_flags']=base+flags
    pairs['availability beyond base']=('base_flags','base')
    pairs['assays beyond availability at intake']=('B','base_flags')
    combos['C_flags']=clinical+flags
    pairs['availability beyond clinical']=('C_flags','C')
    pairs['assays beyond availability']=('CB','C_flags')
    reduced=[f for f in clinical if f not in g['cdr'] and not f.startswith('faq__')]
    combos['C_reduced']=reduced
    combos['CMGB_reduced']=[f for f in full if f not in set(clinical)-set(reduced)]
    pairs['all versus clinical without FAQ or CDR']=('CMGB_reduced','C_reduced')
    scores=estimate('ADNI',d,combos,pairs)
    ref=pd.read_csv(c.SUPP/'out_of_fold_predictions.csv').set_index('RID')
    np.testing.assert_allclose(scores['CMGB'],ref.loc[d.RID,'full_model_oof_probability'],atol=1e-7)
    subset={'C':clinical,'CMGB':full}
    contrast={'all versus clinical':('CMGB','C')}
    hist=dx.merge(co[['RID','index_month']],on='RID')
    ids=hist.loc[(hist.visit_month<hist.index_month)&hist.dx.eq('DEM'),'RID'].unique()
    assert len(ids)==3
    estimate('No earlier dementia',d[~d.RID.isin(ids)],subset,contrast)
    panels={
        'PET status':['amyloid_pet__AMYLOID_STATUS'],
        'Plasma p-tau181':['plasma__PLASMAPTAU181'],
        'Legacy CSF':['csf_legacy__'+k for k in ['ABETA','TAU','PTAU']],
        'Roche CSF':['csf_roche__'+k for k in ['ABETA42','TAU','PTAU']],
        'MRI':g['mri']}
    for label,cols in panels.items():
        frame=d.dropna(subset=cols)
        estimate(label,frame,{'clinical':clinical,'augmented':clinical+cols},
                 {'add observed measures':('augmented','clinical')})
    # Reconstruct source dates from exactly the same selected records as the main pipeline.
    subsequent=hist[hist.visit_month>hist.index_month].groupby('RID').exam_date.min()
    for label,source,field,prefix in [
        ('PET status','UCBERKELEY_AMY_6MM','SCANDATE','amyloid_pet'),
        ('Plasma p-tau181','UGOTPTAU181','EXAMDATE','plasma'),
        ('Legacy CSF','UPENNBIOMK_MASTER','DRAWDTE','csf_legacy'),
        ('Roche CSF','UPENNBIOMK_ROCHE_ELECSYS','EXAMDATE','csf_roche'),
        ('MRI','UCSFFSX7','EXAMDATE','mri')]:
        raw=c.load(source)
        raw['RID']=pd.to_numeric(raw.RID,errors='coerce')
        raw['_month']=raw['VISCODE2' if 'VISCODE2' in raw else 'VISCODE'].map(c.visit_month)
        raw=raw.dropna(subset=['RID','_month'])
        fields=[k.split('__')[1] for k in full if k.startswith(prefix+'__') and k.split('__')[1] in raw]
        raw=c.best_row_per_key(raw,['RID','_month'],fields)
        rec=d[['RID','index_month']].merge(raw[['RID','_month',field]+fields],
             left_on=['RID','index_month'],right_on=['RID','_month'],how='left',validate='one_to_one')
        for k in fields:
            np.testing.assert_allclose(pd.to_numeric(rec[k],errors='coerce'),d[prefix+'__'+k],equal_nan=True)
        date=pd.to_datetime(rec[field],errors='coerce')
        offset=(date-d.index_exam_date).dt.days
        eligible=offset.abs().le(90)&date.lt(d.RID.map(subsequent))
        cols=panels[label]
        frame=d[eligible].dropna(subset=cols)
        print(label,'within window',len(frame),'events',frame.y_convert_2yr.sum(),'after index',offset.loc[frame.index].gt(0).sum(),flush=True)
        if frame.y_convert_2yr.value_counts().reindex([0,1],fill_value=0).min()>=10:
            estimate(label+' dated',frame,{'clinical':clinical,'augmented':clinical+cols},
                     {'add observed measures':('augmented','clinical')})
    orig=c.load('DXSUM').groupby('RID').ORIGPROT
    assert orig.nunique().max()==1
    phase=d.RID.map(orig.first())
    assert phase.notna().all()
    early=phase.eq('ADNI1')
    estimate('ADNI1 to later phases',d[early],subset,contrast,test=d[~early])
    pd.DataFrame(models).to_csv(out/'S10_models.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'S11_contrasts.csv',index=False)

if __name__=='__main__':
    main()
