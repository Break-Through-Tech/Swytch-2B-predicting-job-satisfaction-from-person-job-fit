"""O*NET occupation scores plus four work-appraisal items.

Uses the same split, weights, and metrics as baseline_models.py. Rows missing
an O*NET score are dropped. The O*NET model is fit again on that sample, then
freedom, skill use, growth, and learning are added.

All four GSS items run from 1, high agreement, to 4, low agreement. Each is
reversed with 5 minus the code, so 4 means a lot of freedom, high skill use,
a chance to develop abilities, and a job that requires learning new things.
"""

from __future__ import annotations

import pandas as pd

from baseline_models import INCOME, NUMERIC, DATA_PATH, baseline_models, fit_and_report, lightgbm_model
from fit_models_ONET import ONET_FEATURES, matched_sample


APPRAISAL_ITEMS = ["WKFREEDM", "MYSKILLS", "OPDEVEL", "LEARNNEW"]


def orient_appraisal_items(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep codes 1 through 4 and point every item toward a better situation."""
    out = frame.copy()
    for column in APPRAISAL_ITEMS:
        values = pd.to_numeric(out[column], errors="coerce")
        kept = values.where(values.between(1, 4))
        out[column] = 5 - kept
    return out


def main() -> None:
    frame = orient_appraisal_items(pd.read_csv(DATA_PATH))
    matched = matched_sample(frame)
    dropped = len(frame) - len(matched)
    print(f"Loaded {len(frame):,} rows from {DATA_PATH.name}")
    print(f"O*NET match: {len(matched):,} rows. Dropped {dropped:,} rows missing a score.")
    print("Appraisal items, share answered after orienting codes 1-4:")
    for column in APPRAISAL_ITEMS:
        print(f"  {column}: {matched[column].notna().mean():.1%}")
    print("Same logistic, tree, and forest settings as baseline_models.py.")
    print("LightGBM: 200 trees, learning rate 0.05, at least 20 training rows per leaf.")
    onet = NUMERIC + [INCOME] + ONET_FEATURES
    feature_sets = [
        ("Demographics + own earnings + O*NET", onet),
        ("Demographics + own earnings + O*NET + work appraisals", onet + APPRAISAL_ITEMS),
    ]
    models = baseline_models() + [("LightGBM", lightgbm_model(), False)]
    for model_name, model, scale in models:
        for feature_label, numeric in feature_sets:
            fit_and_report(
                frame=matched,
                label=f"{model_name}: {feature_label}",
                numeric=numeric,
                model=model,
                scale=scale,
            )


if __name__ == "__main__":
    main()
