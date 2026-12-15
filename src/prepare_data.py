import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
RAW_PATH = "data/raw/fake_job_postings.csv"
CLEAN_PATH = "data/processed/emscad_clean.parquet"

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
CAT_COLS = ["department", "employment_type", "required_experience",
            "required_education", "industry", "function"]


def parse_salary(s):
    """'20000-28000' -> (20000, 28000); broken values like 'Oct-15' -> (nan, nan)."""
    if pd.isna(s):
        return np.nan, np.nan
    try:
        nums = [float(p) for p in str(s).split("-") if p != ""]
    except ValueError:
        return np.nan, np.nan
    if len(nums) == 1:
        return nums[0], nums[0]
    if len(nums) == 2:
        return nums[0], nums[1]
    return np.nan, np.nan


def clean(df):
    n0 = len(df)

    # 1) exact duplicates (job_id is always unique, so ignore it)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "job_id"]).copy()
    print(f"Dropped {n0 - len(df)} duplicate posts")

    # 2) salary -> has_salary + min/max (before filling anything)
    df["has_salary"] = df["salary_range"].notna().astype(int)
    parsed = df["salary_range"].apply(parse_salary)
    df["salary_min"] = parsed.str[0]
    df["salary_max"] = parsed.str[1]
    bad = df["has_salary"].eq(1) & df["salary_min"].isna()
    print(f"Unparseable salary values (e.g. 'Oct-15'): {bad.sum()}")
    df = df.drop(columns="salary_range")

    # 3) location -> country / state / city
    loc = df["location"].fillna("").str.split(",", expand=True).reindex(columns=[0, 1, 2])
    df["country"] = loc[0].fillna("").str.strip().replace("", "Unknown")
    df["state"] = loc[1].fillna("").str.strip().replace("", "Unknown")
    df["city"] = loc[2].fillna("").str.strip().replace("", "Unknown")
    df = df.drop(columns="location")

    # 4) fill missing values (missingness is a signal, so we keep the rows)
    df[TEXT_COLS] = df[TEXT_COLS].fillna("")
    df[CAT_COLS] = df[CAT_COLS].fillna("Unknown")

    return df.reset_index(drop=True)

def split(df):
    """70% train / 15% val / 15% test, stratified by label."""
    train, temp = train_test_split(df, test_size=0.30,
                                   stratify=df["fraudulent"], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.50,
                                 stratify=temp["fraudulent"], random_state=SEED)
    # safety check: no post appears in two splits
    ids = [set(p["job_id"]) for p in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    return [p.reset_index(drop=True) for p in (train, val, test)]

if __name__ == "__main__":
    raw = pd.read_csv(RAW_PATH)
    df = clean(raw)
    df.to_parquet(CLEAN_PATH, index=False)

    train, val, test = split(df)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_parquet(f"data/processed/{name}.parquet", index=False)
        print(f"{name:5s}: {len(part):6,} posts | {part['fraudulent'].sum():4} fake "
              f"({part['fraudulent'].mean():.2%})")