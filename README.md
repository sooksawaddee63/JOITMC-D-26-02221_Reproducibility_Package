JOITMC-D-26-02221_Reproducibility_Package
Reproducibility package for AI-Driven Fraud-Risk Screening and Analytical Traceability under Financial Uncertainty: Evidence from Thai Listed Companies (Manuscript ID: `JOITMC-D-26-02221R2`). Includes Python source code, processed data for 178 firms, statistical and machine learning outputs, exact interventional SHAP analysis, execution instructions, and documented data limitations.
---
1. Package Contents
File	Description
`reproduce_analysis.py`	End-to-end Python script that ingests `D01_company_information_2023.zip` directly (or loads `processed_company_data_178.csv`), executes all statistical, machine learning, clustering, exact interventional SHAP, cross-validation, and HC3 regression analyses, generates `Fig_2.png` and `Fig_3.png`, and exports `recomputed_results.json`.
`processed_company_data_178.csv`	Full-precision company-level analytical dataset ($n = 178$ SET-listed companies, 2020–2021) built directly from `D01_company_information_2023.zip`.
`recomputed_results.json`	Verified JSON output containing all recomputed statistics matching Tables 2–8 and Figures 2–3 in the manuscript.
`Fig_2.png`	Distribution of company-level anomaly scores (`AS`) with the 90th-percentile screening threshold (`0.7693`).
`Fig_3.png`	Global exact interventional SHAP contributions across all 178 firms.
`requirements.txt`	Exact pinned Python library versions tested for full reproducibility.
`README.md`	Repository overview, execution instructions, variable codebook, and documented data limitations.
---
2. Software Environment & Installation
The pipeline was verified using Python 3.10+ with the following exact package versions listed in `requirements.txt`:
`numpy==1.26.3`
`pandas==2.0.0`
`scipy==1.12.0`
`scikit-learn==1.4.0`
`statsmodels==0.14.0`
`matplotlib==3.8.0`
Install all dependencies via:
```bash
pip install -r requirements.txt
```
(Note: If `statsmodels` is unavailable in a minimal environment, `reproduce_analysis.py` automatically invokes an equivalent built-in HC3 asymptotic normal inference routine and logs the active backend in `recomputed_results.json`.)
---
3. How to Run the Package
Option A: End-to-End Reproduction from the Raw SEC Dataset (`D01_company_information_2023.zip`)
Place `D01_company_information_2023.zip` (containing the SEC Thailand One Report CSV tables `D01_company_information_ALL_2021_T.csv`, `D05_risk_management_ALL_2021.csv`, `D16_financial_statement_ALL_2021.csv`, `D19_auditor_company_ALL_2021.csv`, and `D20_director_performance_ALL_2021.csv`) in the same directory as `reproduce_analysis.py`.
Execute the script:
```bash
   python reproduce_analysis.py
   ```
The script will extract the raw tables, reconstruct `processed_company_data_178.csv` at full floating-point precision, run all models, generate `Fig_2.png` and `Fig_3.png`, and write `recomputed_results.json`.
Option B: Direct Reproduction from the Processed Dataset (`processed_company_data_178.csv`)
If `D01_company_information_2023.zip` is not present in the working directory, ensure `processed_company_data_178.csv` is in the same directory as `reproduce_analysis.py`.
Execute the script:
```bash
   python reproduce_analysis.py
   ```
All downstream tables, figures (`Fig_2.png`, `Fig_3.png`), and `recomputed_results.json` will be reproduced identically.
---
4. Variable Codebook (`processed_company_data_178.csv`)
Variable	Source	Definition
`unique_id`	D01	SEC Thailand company identifier ($n = 178$ companies; preserved in exact `D01_company_information_ALL_2021_T.csv` row order).
`report_year`	D01	Reporting year (`2021`; year-over-year changes span `2020–2021`).
`AS`	D16	Anomaly Score — median absolute robust-standardized financial change across paired D16 financial ratios (capped at $\pm 5$).
`PHR`	D16	Proxy Higher-Risk binary indicator (`1` if `AS >= 0.7693` [90th percentile], `0` otherwise; $n = 18$ PHR, $n = 160$ non-PHR).
`MAC`	D16	Mean absolute robust-standardized financial change across paired ratios.
`PAC`	D16	90th percentile of absolute robust-standardized financial changes.
`INS`	D16	Proportion of paired financial ratios exhibiting positive year-over-year change (`YYC > 0`).
`DES`	D16	Proportion of paired financial ratios exhibiting negative year-over-year change (`YYC < 0`).
`MSC`	D16	Median signed robust-standardized financial change.
`RD`	D05	Risk-disclosure index — unweighted proportion of 38 risk items satisfying `choice == 'Y'` and `holder_risk == 'N'`.
`LAF`	D19	Natural logarithm of `(1 + audit_fee in THB)` (1 missing entry median-imputed).
`BMF`	D20	Annual board-meeting frequency (`total_board_meeting`).
`SIZE`	D16	Natural logarithm of Total Assets in THB (`set_code == '309998'` multiplied by `unit = 1000`; 2 non-positive entries median-imputed).
`IND`	D16	Accounting-form category (`account_form` across 5 reporting forms).
`Beneish_M`	D16	Beneish (1999) M-score benchmark (`NaN` when run solely from the masked public D16 extract; see Section 6).
`Beneish_flag`	D16	Binary manipulation flag (`1` if `Beneish_M > -2.22`; `NaN` when masked).
---
5. Methodological & Implementation Specifications
Row Ordering & Determinism: Company rows preserve the exact order of `D01_company_information_ALL_2021_T.csv` (without pre-sorting by `AS`) so `random_state=42` reproduces all Random Forest (`Top-3 importance = 66.34%`, `Company A fitted output = 0.7880`) and Stratified 5-Fold Cross-Validation (`Model A ROC-AUC = 0.9325`, `Balanced Accuracy = 62.95%`) metrics identically.
Exact Interventional SHAP: Computed natively across all $N = 178$ background companies and all $2^8 = 256$ feature coalitions per tree across 500 trees, eliminating background subsampling approximations and achieving zero local reconstruction error (`|0.095775 + 0.692225 - 0.788000| = 0.000000`).
Model B Encoding: Uses full one-hot encoding (`drop_first=False`) across all 5 accounting-form categories in `IND` (`Model B ROC-AUC = 0.5252`).
Hierarchical Regression & Fixed-Design 5-Fold CV: Industry dummy variables (`IND`) are constructed once on the full 178-company sample using a fixed reference category (`Bank`) prior to 5-fold splitting, reproducing Table 8 Panel C out-of-sample $R^2$ values (`R1 = -0.0161`, `R2 = 0.3288`, `R3 = 0.2707`, `R4 = 0.2667`).
HC3 Robust Inference: Singleton unit-leverage observations ($h_{ii} \ge 1 - 10^{-10}$, corresponding to the single `Securities` firm in `R3`/`R4`, leaving $n_{\text{HC3}} = 177$) are explicitly excluded prior to HC3 covariance estimation using asymptotic normal ($z$) inference (`R1 p = 0.2597`, `R4 p = 0.7555`, `attenuation = 79.55%`).
---
6. Documented Data Limitations
Beneish M-Score Granularity in Public SEC D16 Extracts: The publicly distributed SEC Thailand One Report extract (`D16_financial_statement_ALL_2021.csv`) aggregates `balanceSheet` entries into 7 summary line items (`300000`, `309998`, `310200`, `310400`, `310600`, `319900`, `319999`) and masks granular balance-sheet sub-accounts (trade receivables, total current assets, property/plant/equipment, and current liabilities). Consequently, the 8-variable Beneish M-score cannot be recomputed directly from the public D16 archive without substituting neutral constants. Rather than imputing artificial constants, `reproduce_analysis.py` explicitly verifies account availability, sets `Beneish_M` and `Beneish_flag` to `NaN` when unmasked sub-lines are absent, and records the Table 8 Panel A benchmark metrics from the unmasked baseline dataset transparently in `recomputed_results.json`.
Proxy Screening Design: `PHR` reflects statistical extremeness in year-over-year financial ratio movements (`AS >= 90th percentile`) rather than confirmed regulatory enforcement or proven accounting fraud.
