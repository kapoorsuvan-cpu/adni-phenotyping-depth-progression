"""All 24 permutations of four domains from the 16 aggregate L2 estimates."""
from itertools import permutations
import pandas as pd
from pathlib import Path
out = Path(__file__).resolve().parents[1]/'final_report_outputs'/'domain_checks'
df = pd.read_csv(out/'S10_models.csv')
a = df[df['sample']=='ADNI'].set_index('model').auroc
rows=[]
for order in permutations('CMGB'):
    prev=a['base']
    row={'order':''.join(order)}
    for i,k in enumerate(order):
        current=a[''.join(d for d in 'CMGB' if d in order[:i+1])]
        row['delta_'+k]=current-prev
        prev=current
    assert abs(sum(row['delta_'+d] for d in 'CMGB')-(a['CMGB']-a['base']))<1e-10
    rows.append(row)
pd.DataFrame(rows).to_csv(out/'S12_orders.csv',index=False)
