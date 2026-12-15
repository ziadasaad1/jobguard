# JobGuard

## Data setup
1. Download `fake_job_postings.csv` from Kaggle (shivamb/real-or-fake-fake-jobposting-prediction) into `data/raw/`.
2. `pip install -r requirements.txt`
3. `python src/prepare_data.py` → creates `data/processed/{train,val,test}.parquet` (seed 42, stratified 70/15/15, 281 duplicates removed).
