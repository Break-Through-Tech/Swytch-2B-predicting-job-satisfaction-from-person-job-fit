"""O*NET occupation scores plus work conditions and work appraisals.

Uses the same split, weights, and metrics as baseline_models.py. Rows missing
an O*NET score are dropped. The O*NET model is fit again on that sample, then
both work blocks are added together.
"""

from __future__ import annotations

import pandas as pd

from baseline_models import INCOME, NUMERIC, DATA_PATH, baseline_models, fit_and_report, lightgbm_model
from fit_models_ONET import ONET_FEATURES, matched_sample
from fit_models_work_appr import APPRAISAL_ITEMS, orient_appraisal_items
from fit_models_work_con import WORK_ITEMS, orient_work_items


def main() -> None:
    frame = orient_appraisal_items(orient_work_items(pd.read_csv(DATA_PATH)))
    matched = matched_sample(frame)
    dropped = len(frame) - len(matched)
    work_items = WORK_ITEMS + APPRAISAL_ITEMS
    print(f"Loaded {len(frame):,} rows from {DATA_PATH.name}")
    print(f"O*NET match: {len(matched):,} rows. Dropped {dropped:,} rows missing a score.")
    print("Work items, share answered after orienting codes 1-4:")
    for column in work_items:
        print(f"  {column}: {matched[column].notna().mean():.1%}")
    print("Same logistic, tree, and forest settings as baseline_models.py.")
    print("LightGBM: 200 trees, learning rate 0.05, at least 20 training rows per leaf.")
    onet = NUMERIC + [INCOME] + ONET_FEATURES
    feature_sets = [
        ("Demographics + own earnings + O*NET", onet),
        ("Demographics + own earnings + O*NET + work conditions and appraisals", onet + work_items),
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
