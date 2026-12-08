# Network Attack Detection — Intelligent Systems Final Examination
Miras Kamatay. Comparing Random Forest, XGBoost and class-weighted Random Forest on CSE-CIC-IDS2018.

## Dataset and attribution
A Realistic Cyber Defense Dataset (CSE-CIC-IDS2018), Communications Security Establishment and Canadian Institute for Cybersecurity.
Official registry: https://registry.opendata.aws/cse-cic-ids2018/
Dataset documentation and license: https://www.unb.ca/cic/datasets/ids-2018.html
Redistribution and use require dataset attribution and an AWS link. The original data are not included.
Download the processed CSVs for 20 and 21 February 2018 from the official AWS bucket into cic_data/. Match filenames and SHA-256 values in final_evidence/stage1_results/summary.json. Do not download the entire bucket unnecessarily.
The dataset license is separate from the project scripts and third-party dependencies.

## Reproduction
Windows, Python 3.14.3, 8 GB RAM. Install the recorded environment:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --only-binary=:all: -r requirements.txt
python prepare_data.py --data cic_data --out stage1_results
python split_data.py --stage1 stage1_results --out stage2_results
python export_data.py --stage1 stage1_results --stage2 stage2_results --out stage3_data --train-cap 300000
python train_models.py --data stage3_data --out stage3_results --jobs 2
python final_test.py --data stage3_data --selection stage3_results --out stage4_results --jobs 2
python plot_results.py --evidence final_evidence --out figures
```
Use fresh output directories. The bundled final_evidence contains the original executed experiment's small aggregate results. Plotting uses those records; replace the evidence with equivalent outputs for a new run.
Global canonical float32 deduplication, disjoint representative temporal blocks, but overlapping original connected groups. Not independent-session evaluation.
Hyperparameters selected on validation only, final testing on the same held-out set for five seeds. Weighted RF did not meet the improvement hypothesis.
AI assistance was used for script development and verification; experiments were executed by the student locally.

## Method references
Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32. https://doi.org/10.1023/A:1010933404324
Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD. https://doi.org/10.1145/2939672.2939785
The implementations use installed scikit-learn and XGBoost packages rather than vendored library source.
