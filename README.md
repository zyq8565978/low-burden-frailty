# Low-burden frailty assessment

Research code for frailty assessment using questionnaire response behavior and medical history across HRS, ELSA, MHAS, SHARE, and CHARLS.

This archive separates the primary external validation in China from the five-cohort companion analysis. It includes synthetic tests that run without access to participants, trained models, or study outputs.

## Where to start

| Question | Code |
| --- | --- |
| How were questionnaire features, missing responses and frailty measures constructed? | [Measurement](methods/V3/), [questionnaire representation](methods/lqr_fi_joint_gain_v2_representation/), [domains](methods/domains/) |
| Where are the prediction and validation methods? | [Primary analysis](methods/T1/), [companion analysis](methods/C9/), [earlier visit](methods/Gao/prospective/), [response history](methods/prospective/) |
| How were training sources valued and labeling budgets allocated? | [Coalition values](methods/coalition/coalition_math.py), [budget allocation](methods/label_savings/design.py) |
| How were the full external SHAP paths and performance metrics computed? | [Permutation paths](runtime/T1_FULL/path_core.py), [evaluation](runtime/T1_FULL/evaluate.py), [ROC and precision–recall](runtime/T1_FULL/old_curves.py), [aggregation](runtime/T1_FULL/aggregate.py) |
| How were the five-cohort explanations processed? | [Baseline engine](runtime/FULL_5070/), [individual fallback](runtime/POINTWISE_128/), [cached inference](runtime/FAST_128/), [screening and recovery](runtime/GROUP_128/) |
| How were the figures drawn? | [Versioned plotting sources](figures/codex_outputs/) |

## Analysis populations

- **Primary external validation.** The full CHARLS analysis covers 3,589 distinct participants across two questionnaire families. The affective and somatic sets overlap. The primary model uses the original development and calibration design. Cross-machine verification and evaluation routines are in [T1_FULL](runtime/T1_FULL/).
- **Five-cohort companion analysis.** The full set contains 13,396 participants, including 3,586 in the CHARLS somatic questionnaire group. This analysis was evaluated separately. Keep its attributions separate from the primary external model.
- **Earlier development runs.** Files under `methods/` include historical 128-person and 160-person SHAP analyses. These are retained for methodological provenance. For full runs, follow the corresponding modules under `runtime/`. The archived plotting and calculation code contains aggregate constants, comparisons and quality checks.

## Test with synthetic data

Use a separate Python 3.12 environment. On Windows, run the following commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -B verify.py
```

The test command uses fabricated cohorts, synthetic scores and deterministic classifier substitutes. Tests cover coalition accounting, label budgets, ROC and precision–recall calculations, permutation paths, data alignment, batch checks, individual fallback, and recovery. Windows checkpoint tests use temporary directories and the current account's data-protection API. The `methods` and `charls` groups can also be invoked individually with `python -B verify.py methods` and `python -B verify.py charls`. The `five` group requires Windows. No GPU or cohort data are needed for these tests.

## Reproduction boundaries

The archived research runners require licensed cohort inputs, approved local adapters, protected manifests, model weights and the original offline environment. They retain their original checks on paths, versions, files and interactive authorization. The numerical tests validate selected code paths only. Reproducing participant-level results requires the authorized environment.

The original model environment uses TabPFN v2.0.9. [Environment specifications](runtime/setup5070.py) describe the five-cohort GPU setup. The test dependency list covers only the synthetic CPU suite.

The graphics sources are organized by the version that drew each figure. Version 5 supplies Figure 2 with its regular-weight heatmap labels, version 6 supplies Figure 4, version 8 supplies Figures 3 and 5, and version 11 supplies Figure 1 and the supplementary figures. They require local source tables, layout specifications, fonts, validation manifests and, for assembly, the locked earlier plates. The archived test for the primary paths resolves its reference implementation under `methods/`. Plotting command examples use a generic Python executable. The regular-weight matrix module is also copied beside its caller for import resolution.

## Data handling

Keep this repository private. Obtain access to each cohort through its own data custodian. Never commit participant records, person-level SHAP values, model checkpoints, identity maps, credentials, manuscript drafts or protected source tables. The default ignore rules allow only specified documentation and source code. Review every staged change before publishing.

