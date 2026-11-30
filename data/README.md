# Data

This project uses **OPP-115** (Wilson et al., ACL 2016): 115 website privacy policies,
split into 3,792 paragraphs and labelled by law students with data practice categories.

The dataset is licensed CC BY-NC, so it is **not committed** to this repo.

## Get it

The training script reads the copy kept in the Polisis benchmark repo, which has the
paragraph text per policy (`raw_data/`) and the majority vote labels (`datasets/Majority/`):

```bash
git clone --depth 1 https://github.com/SmartDataAnalytics/Polisis_Benchmark data/raw/Polisis_Benchmark
python scripts/prepare_data.py
```

This creates `data/processed/opp115_majority.csv` (3,392 paragraphs that have at least one
majority label, 115 policies).

Official source of OPP-115: https://usableprivacy.org/data
