"""Subject bootstrap with model selection and preprocessing repeated within each replicate."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from joblib import Parallel, delayed
from scipy.special import expit
import run_final_analysis as c
from run_domain_checks import out
def transform(x,tr,te):
    imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    a=imp.fit_transform(x[tr])
    sc=StandardScaler().fit(a)
    return sc.transform(a),sc.transform(imp.transform(x[te]))
def refit(x,y,idx,cols,k=5):
    # Split unique individuals before expanding multiplicities, also for tuning.
    unique,cnt=np.unique(idx,return_counts=True)
    score=np.zeros(len(y))
    x=x[:,cols]
    outer=StratifiedKFold(k,shuffle=True,random_state=42)
    for fold,(a,b) in enumerate(outer.split(unique,y[unique]),1):
        loss=[]
        for i,j in StratifiedKFold(4,shuffle=True,random_state=42+fold).split(a,y[unique[a]]):
            tr=np.repeat(unique[a[i]],cnt[a[i]])
            te=np.repeat(unique[a[j]],cnt[a[j]])
            X,Z=transform(x,tr,te)
            m=LogisticRegression(solver="lbfgs",tol=1e-7,max_iter=3000,warm_start=True)
            ll=[]
            for C in c.C_GRID:
                z=m.set_params(C=C).fit(X,y[tr]).decision_function(Z)
                ll.append(np.mean(np.logaddexp(0,z)-y[te]*z))
            loss.append(ll)
        X,Z=transform(x,np.repeat(unique[a],cnt[a]),unique[b])
        m=LogisticRegression(C=c.C_GRID[np.argmin(np.mean(loss,axis=0))],solver='lbfgs',tol=1e-7,max_iter=3000)
        score[unique[b]]=m.fit(X,np.repeat(y[unique[a]],cnt[a])).decision_function(Z)
    return roc_auc_score(y[idx],score[idx])
def run(seed,x,y,sets):
    idx=np.arange(len(y)) if seed==0 else np.random.default_rng(seed).choice(len(y),len(y))
    return [refit(x,y,idx,s) for s in sets]
if __name__=='__main__':
    co,_=c.build_cohort(c.diagnosis_backbone())
    d,_=c.build_analysis_data(co)
    g,s=c.feature_sets(d)
    full=list(s.values())[-1];cl=full[:26]
    results=[]
    for label,frame,features in [('ADNI',d,[cl,full,cl+g['mri']]),('PET observed',d.dropna(subset=['amyloid_pet__AMYLOID_STATUS']),[cl,cl+['amyloid_pet__AMYLOID_STATUS']]),('MRI observed',d.dropna(subset=g['mri']),[cl,cl+g['mri']])]:
        x=frame[full].values;y=frame.y_convert_2yr.values
        sets=[[full.index(f) for f in fs] for fs in features]
        a=np.asarray(Parallel(n_jobs=6,verbose=5)(delayed(run)(i,x,y,sets) for i in range(301)))
        for j in range(1,len(sets)):
            delta=a[:,j]-a[:,0];low,high=np.quantile(delta[1:],[.025,.975])
            results.append(dict(sample=label,added='all' if label=='ADNI' and j==1 else label.split()[0] if label!='ADNI' else 'MRI',replicates=300,delta=delta[0],lower=low,upper=high,median=np.median(delta[1:])))
        print(results,flush=True)
        pd.DataFrame(results).to_csv(out/'S15_refit.csv',index=False)
