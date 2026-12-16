"""Post hoc UPenn plasma assay comparison. Run from scripts/ beside run_final_analysis.py."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
import run_final_analysis as core


def main():
    dx = core.diagnosis_backbone()
    co, _ = core.build_cohort(dx)
    df, _ = core.build_analysis_data(co)
    _, stages = core.feature_sets(df)
    dated = dx.merge(co[["RID", "index_month", "y_convert_2yr"]], on="RID")
    dementia = dated[dated.dx.eq("DEM")]
    print("Earlier dementia", dementia.loc[dementia.visit_month < dementia.index_month, "RID"].nunique())
    print("Stable with later dementia", dementia.loc[(dementia.y_convert_2yr == 0) &
          (dementia.visit_month > dementia.index_month + 24), "RID"].nunique())
    groups, _ = core.feature_sets(df)
    print("All 13 biomarkers observed",len(df[groups["biomarkers"]].dropna()))
    clinical = stages["6 + Broad cognition"]
    assert len(clinical) == 26
    for source, field in [("C2N_PRECIVITYAD2_PLASMA", "pT217_C2N"),
                          ("UPENN_PLASMA_FUJIREBIO_QUANTERIX", "pT217_F")]:
        raw = core.load(source)
        raw["index_month"] = raw.VISCODE2.map(core.visit_month)
        raw[field] = pd.to_numeric(raw[field], errors="coerce")
        raw["draw"] = pd.to_datetime(raw.EXAMDATE, errors="coerce")
        sample = df.merge(raw[["RID", "index_month", field, "draw"]].dropna(subset=[field]),
                          on=["RID","index_month"], how="inner", validate="one_to_many")
        assert sample.RID.is_unique and (sample[field] > 0).all()
        print(source, "numeric visit matches", len(sample))
    future = dx.merge(co[["RID", "index_month"]], on="RID")
    next_date = future[future.visit_month > future.index_month].groupby("RID").exam_date.min()
    lag = (sample.draw - sample.index_exam_date).dt.days
    print("within 90 days", lag.abs().le(90).sum())
    eligible = lag.abs().le(90) & sample.draw.lt(sample.RID.map(next_date))
    data = sample.loc[eligible].sort_values("RID").reset_index(drop=True)
    y = data.y_convert_2yr.to_numpy(dtype=int)
    print("n, events, draws after index date", len(y), y.sum(), (lag[eligible]>0).sum())
    print("same analytic sample for both models")
    scores = []
    for label, columns in [("Clinical", clinical), ("Clinical + plasma p-tau217", clinical+[field])]:
        pred, _ = core.nested_oof_classification(data, columns)
        assert np.isfinite(pred).all()
        scores.append(pred)
        print(label, "AUROC", roc_auc_score(y,pred), "Brier", brier_score_loss(y,pred))
    delta, lo, hi, _ = core.paired_auc_comparison(y,scores[1],scores[0],n=3000,seed_offset=217)
    print("Paired change in AUROC and 95% percentile interval", delta, lo, hi)


if __name__ == "__main__":
    main()
