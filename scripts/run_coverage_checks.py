"""Same assays and comparator as in the measured subsets, now with imputation in all participants."""
import run_final_analysis as c
from run_domain_checks import estimate,models,contrasts,out
import pandas as pd
def main():
    co,_=c.build_cohort(c.diagnosis_backbone())
    d,_=c.build_analysis_data(co)
    g,s=c.feature_sets(d)
    cl=s['6 + Broad cognition']
    full=s['9 + AD biomarkers']
    panels={'PET':['amyloid_pet__AMYLOID_STATUS'],'Plasma':['plasma__PLASMAPTAU181'],
        'Legacy':['csf_legacy__'+k for k in ['ABETA','TAU','PTAU']],
        'Roche':['csf_roche__'+k for k in ['ABETA42','TAU','PTAU']],'MRI':g['mri']}
    sets={'clinical':cl,'full':full}
    pairs={}
    for label,cols in panels.items():
        sets[label]=cl+cols
        pairs[label+' over clinical']=(label,'clinical')
    for label,x in [('clinical',cl),('full',full)]:
        sets[label+'_reduced']=[k for k in x if k not in ['cdr__CDRSB','faq__FAQTOTAL']]
    pairs['increment without CDR and FAQ minus increment with both']=('full_reduced','clinical_reduced','full','clinical')
    estimate('ADNI',d,sets,pairs)
    tab=pd.DataFrame(contrasts)
    perf=pd.DataFrame(models).set_index('model')
    tab['auroc']=tab.expression.str.split().str[0].str[1:].map(perf.auroc)
    tab['brier']=tab.expression.str.split().str[0].str[1:].map(perf.brier)
    tab.loc[tab.index[-1],['auroc','brier']]=float('nan')
    tab.to_csv(out/'S14_coverage.csv',index=False)
    print(tab.iloc[:,[3,5,6,7]].to_string(index=False))
if __name__=='__main__':
    main()
