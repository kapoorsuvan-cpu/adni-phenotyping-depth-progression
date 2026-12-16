# Staged Information Value for Predicting 24-Month Progression From Mild Cognitive Impairment to Dementia

This repository contains the 14 analysis scripts and runner used for the revised manuscript. The study compares cognitive and functional assessments with MRI, APOE and biomarkers in 1,004 ADNI participants. It evaluates how test order, availability and measurement dates affect discrimination and calibration. The OASIS-2 analysis assesses feasibility only.

## Reproduce the analysis

1. Install [uv](https://docs.astral.sh/uv/) and obtain approved [ADNI access](https://adni.loni.usc.edu/data-samples/adni-data/).
2. Place all 18 exports in `csvs/` using the names in [Data requirements](DATA_REQUIREMENTS.md). The automated header check covers the 16 core files. The full run also requires both p-tau217 files.
3. From the repository root, run the following command.

```bash
bash run_all.sh
```

The runner uses Python 3.14 and the frozen environment. It downloads the public OASIS-2 workbook if absent. Use a clean output directory for each run. The scripts retain earlier outputs, and several checks expect the cohort size and coverage in the study extract. New data releases can change those counts.

**Keep all raw data and local outputs private.** The directory `final_report_outputs/` includes participant-level predictions. Never commit or upload it, `csvs/` or `external_data/`. The repository distributes code and documentation only.

## Analysis guide

| Script | Purpose |
| --- | --- |
| [run_final_analysis.py](scripts/run_final_analysis.py) | Cohort construction, nine stages, compact panels, continuous outcomes and sensitivity checks |
| [run_kitchen_sink_baseline.py](scripts/run_kitchen_sink_baseline.py) | All 66 predictors, three algorithms and permutation importance |
| [run_ptau217.py](scripts/run_ptau217.py) | Plasma coverage and paired comparison printed to the terminal |
| [run_oasis2_replication.py](scripts/run_oasis2_replication.py) | Separate feasibility analysis using the public workbook |
| [run_domain_checks.py](scripts/run_domain_checks.py) and [summarize_orders.py](scripts/summarize_orders.py) | Domain subsets and all 24 orders |
| [run_split_checks.py](scripts/run_split_checks.py) and [run_coverage_checks.py](scripts/run_coverage_checks.py) | Partition sensitivity and observed versus imputed panels |
| [refit.py](scripts/refit.py) and [audit.py](scripts/audit.py) | Participant bootstrap refits, phase comparisons, solver checks and recalibration |
| [elastic_orders.py](scripts/elastic_orders.py), [timing.py](scripts/timing.py) and [panel_intervals.py](scripts/panel_intervals.py) | Algorithm sensitivity, index-date restriction and adjusted intervals |

The runner generates analysis outputs locally. Tables S1–S9 correspond to local tables 2–10. The unrestricted results are in `final_report_outputs/kitchen_sink/`. The revision analyses write tables S10–S23 to `final_report_outputs/domain_checks/`. The old Word generator was specific to an earlier analysis and is available in Git history.

## Post hoc comparisons (Tables S10–S14)

Use the supplied script versions together. In addition to the main analysis columns, retain ORIGPROT in DXSUM and the source dates SCANDATE (amyloid PET), DRAWDTE (legacy CSF) and EXAMDATE (plasma, Roche CSF and structural MRI). Each script runs as a separate Python process. For a targeted rerun after the primary analysis, execute run_domain_checks.py, summarize_orders.py, run_split_checks.py and run_coverage_checks.py in that order from scripts/. Aggregate tables are written to final_report_outputs/domain_checks. The first script checks that all 1,004 full-model predictions match the original staged L2 predictions to numerical tolerance. The OASIS-2 analysis uses the public longitudinal spreadsheet, including derived MRI measures, without image access.

S10 gives performance, predictor counts before missingness indicators, mean predicted risk and observed event fractions. The base is age, sex, education and depressive symptoms. Every lettered model includes the base. C adds all 22 remaining cognitive and functional predictors, M the 26 MRI measures, G APOE epsilon-4 count and B the 13 biomarker variables. Their letter order in S10 and S11 identifies the set of features. The flags suffix adds 13 measurement indicators without biomarker values. Reduced models omit CDR-SB and FAQ. The phase holdout trains in the 384 ADNI1 participants and uses the 620 remaining participants for testing. After training-only coverage screening, 25 and 61 predictors remain.

S11 reports paired AUROC differences, or differences of paired gains for four-term expressions. Plus and minus signs apply to AUROCs in the named sample. The stratified percentile intervals condition on predictions and do not adjust for multiplicity. Each observed test comparison uses all 26 clinical predictors, with fold-specific imputation, and requires the added measures to be observed. PET uses binary amyloid status alone. Legacy CSF uses ABETA, TAU and PTAU. Roche CSF uses ABETA42, TAU and PTAU. Plasma uses PLASMAPTAU181. MRI uses the full 26-variable MRI block. Dated rows also require a recorded measurement within 90 days either side of the index visit and before the next dated diagnostic visit.

S12 lists the 24 orders of C, M, G and B. The changes within each row sum to the full AUROC minus the base AUROC. Each domain mean weights all orders equally. S13 varies the random seed for the nested procedure from 42 to 46. Seed 42 comes from S11. ADNI denotes all predictors versus clinical predictors. The other rows compare each observed panel with the clinical model within the same participants. S14 adds the same panels one at a time in the full cohort with imputation. Its last line estimates the change in incremental AUROC when removing FAQ and CDR-SB from both models. This contrast has no single AUROC or Brier score. Differences across overlapping cohorts are descriptive.

## Additional robustness checks

The scripts included here supersede the earlier repository version. The corrected L2 analysis uses lbfgs with an unpenalized intercept. NEUROBAT uses the most complete form first within each nominal month, then fills missing subtests from co-occurring forms. The MoCA total is used as recorded. In this extract all GO and ADNI2 totals are missing. Counts by collection protocol differ from counts by original enrollment.

Run the five final analysis scripts as separate processes after the steps above. All outputs below are in final_report_outputs/domain_checks. The analytic scripts use joblib for parallel fitting. The bootstrap may take several minutes or longer.

* S15 reports 300 participant bootstrap refits with a fresh nested analysis per sample. Duplicate participants remain in the same fold, with multiplicity in fitting and scoring. Replicate zero checks the original point estimate. The L2 path warm-starts optimization for the inner grid. The intervals are approximate and unadjusted.
* S16 reports numbers observed by enrollment group and outcome for each input. S17 compares solvers, removal of indicators, individual feature omissions, subgroup fitting, restricting evaluation and then training in fixed folds, and recalibration. Read each augmented model against its matching clinical reference. The pre-index PET check uses collection dates from day -90 through day 0. It does not require a dated subsequent assessment. S11 requires one. The audit also prints summary statistics on excluded participants, race and ethnicity, and MoCA totals.
* S18 and S19 repeat all orders and the staged comparison by elastic net. S20 to S22 use the original cohort, masking dynamic measures with missing dates or dates outside the inclusive 90 days through index. Dates are visits, scans or sample collection dates. Genotype and demographic measures are retained. The date check describes measurement timing and cannot establish the date of result disclosure.
* S23 provides pointwise 99% percentile bounds conditional on predictions for the five observed panels, using a Bonferroni adjustment within this group (20,000 stratified paired samples). They do not adjust the other exploratory analyses.
