"""Aggregate checks of enrollment, measurement availability, timing and calibration."""
import run_final_analysis as c
import run_kitchen_sink_baseline as k
from run_domain_checks import out
from scipy.special import logit,expit
from scipy.optimize import brentq
import pandas as pd,numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
def metrics(y,p):
    z=logit(np.clip(p,1e-8,1-1e-8))
    m=LogisticRegression(C=np.inf,tol=1e-9).fit(z[:,None],y)
    return dict(n=len(y),events=sum(y),observed=y.mean(),pred=p.mean(),auc=auc(y,p),brier=((y-p)**2).mean(),intercept=m.intercept_[0],slope=m.coef_[0,0])
def main():
    dx=c.diagnosis_backbone()
    co,_=c.build_cohort(dx)
    d,_=c.build_analysis_data(co)
    g,s=c.feature_sets(d)
    full=list(s.values())[-1];cl=full[:26];pet=['amyloid_pet__AMYLOID_STATUS'];mri=g['mri']
    d['phase']=d.RID.map(c.load('DXSUM').groupby('RID').ORIGPROT.first())
    phase=d.phase.eq('ADNI1')
    y=d.y_convert_2yr.to_numpy()
    rows=[]
    for lab,mask in [('ADNI1',phase),('GO and later',~phase)]:
        for event in [0,1]:
            x=d[mask&(y==event)]
            rows.append(dict(phase=lab,event=event,n=len(x),**x[full].count().to_dict()))
    pd.DataFrame(rows).to_csv(out/'S16_availability.csv',index=False)
    print('availability',pd.DataFrame(rows)[['phase','event','n','moca__MOCA',*pet,'neuro__LDELTOTAL']])
    demo=c.rid_table("PTDEMOG",["PTRACCAT","PTETHCAT"],"demo")
    print(d.merge(demo,on='RID',how='left')['demo__PTRACCAT'].value_counts(dropna=False))
    print(d.merge(demo,on='RID',how='left')['demo__PTETHCAT'].value_counts(dropna=False))
    mo=c.load('MOCA'); print(mo.groupby('COLPROT').MOCA.agg(['size','count']))
    allm=dx[dx.dx.eq('MCI')].drop_duplicates('RID').rename(columns={'visit_month':'index_month','visit_code':'index_visit_code','exam_date':'index_exam_date'})
    aa,_=c.build_analysis_data(allm);aa['included']=aa.RID.isin(d.RID)
    print(aa.groupby('included')[['age','female','mmse__MMSCORE','cdr__CDRSB',*pet]].agg(['count','mean']).to_string())
    raw=c.load('NEUROBAT');raw['_month']=raw.VISCODE2.map(c.visit_month)
    old=c.best_row_per_key(raw,['RID','_month'],[v.split('__')[1] for v in cl if v.startswith('neuro__')])
    legacy=d.copy()
    for col in cl:
        if col.startswith('neuro__'):
            legacy[col]=old.set_index(['RID','_month'])[col.split('__')[1]].reindex(pd.MultiIndex.from_frame(d[['RID','index_month']])).to_numpy()
    def pred(frame,cols,solver='lbfgs',flags=True,elastic=False,restrict=None):
        pipe,grid=k.model_specs()['elastic_net_logistic' if elastic else 'l2_logistic']
        pipe.set_params(prep__num__impute__add_indicator=flags)
        if not elastic:pipe.set_params(model__solver=solver,model__tol=1e-4 if solver=='liblinear' else 1e-7)
        a=frame.y_convert_2yr.to_numpy()
        p=np.full(len(a),np.nan)
        for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(frame,a),1):
            if restrict is not None:tr=tr[restrict[tr]];te=te[restrict[te]]
            cv=StratifiedKFold(4,shuffle=True,random_state=42+fold)
            fit=c.GridSearchCV(pipe,grid,cv=cv,scoring='neg_log_loss',n_jobs=-1).fit(frame.iloc[tr][cols],a[tr])
            p[te]=fit.predict_proba(frame.iloc[te][cols])[:,1]
        return p
    checks=[]
    def record(name,frame,features,**kw):
        pr=pred(frame,features,**kw)
        mask=np.isfinite(pr)
        checks.append(dict(model=name,**metrics(frame.y_convert_2yr.to_numpy()[mask],pr[mask])))
        return pr
    record('Old join liblinear',legacy,full,solver='liblinear')
    record('Old join lbfgs',legacy,full)
    record('Revised join liblinear',d,full,solver='liblinear')
    pc=record('Clinical',d,cl);pf=record('All',d,full)
    for key,x in [('Clinical',cl),('All',full)]:
        record(key+' no flags',d,x,flags=False)
        record(key+' later only',d[~phase],x)
        record(key+' ADNI1 only',d[phase],x)
        record(key+' later no flags',d[~phase],x,flags=False)
        record(key+' elastic',d,x,elastic=True)
    for name,xx in [('PET',pet),('MRI',mri)]:
        mask=d[xx].notna().all(axis=1).to_numpy()
        pa=record(name+' all',d,cl+xx)
        for key,p in [('clinical',pc),('augmented',pa)]:
            checks.append(dict(model=name+' observed evaluation '+key,**metrics(y[mask],p[mask])))
        record(name+' restricted clinical',d,cl,restrict=mask)
        record(name+' restricted augmented',d,cl+xx,restrict=mask)
        record(name+' later only',d[~phase],cl+xx)
        record(name+' no flags',d,cl+xx,flags=False)
        record(name+' observed elastic clinical',d[mask],cl,elastic=True)
        record(name+' observed elastic augmented',d[mask],cl+xx,elastic=True)
    for col in cl[4:]:
        record('Drop '+col,d,[f for f in cl if f!=col])
    for label,features in [('Clinical',cl),('All',full)]:
        x=[f for f in features if d.loc[phase,f].count()>=25]
        fit=c.GridSearchCV(c.model_pipe(),{'model__C':c.C_GRID},cv=StratifiedKFold(4,shuffle=True,random_state=42),scoring='neg_log_loss',n_jobs=-1).fit(d.loc[phase,x],y[phase])
        z=fit.decision_function(d.loc[~phase,x]);yt=y[~phase]
        checks.append(dict(model=label+' transfer',**metrics(yt,expit(z))))
        q=z.copy()
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=42).split(z,yt):
            q[te]+=brentq(lambda a:expit(z[tr]+a).mean()-yt[tr].mean(),-40,40)
        checks.append(dict(model=label+' recalibrated',**metrics(yt,expit(q))))
    raw=c.load('UCBERKELEY_AMY_6MM')
    raw['_month']=raw.VISCODE2.map(c.visit_month)
    r=c.best_row_per_key(raw,['RID','_month'],['AMYLOID_STATUS','CENTILOIDS'])
    dates=d[['RID','index_month']].merge(r[['RID','_month','SCANDATE']],left_on=['RID','index_month'],right_on=['RID','_month'],how='left')
    lag=(pd.to_datetime(dates.SCANDATE)-d.index_exam_date).dt.days
    z=d[lag.between(-90,0)&d[pet[0]].notna()]
    print('pre PET',len(z),z.y_convert_2yr.sum())
    if z.y_convert_2yr.sum()>=10:
        record('Prior PET clinical',z,cl);record('Prior PET augmented',z,cl+pet)
    pd.DataFrame(checks).to_csv(out/'S17_audit.csv',index=False)
if __name__=='__main__':main()
