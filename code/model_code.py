"""Model code for submission_robust.csv / submission_recent.csv
Usage:  python model_code.py robust     (all 24 months)
        python model_code.py recent     (months 15-24 only)
Needs base.pkl (run make_base.py first) and features.py in the same folder.
"""
import pandas as pd, numpy as np, sys, gc
import features as F
from sklearn.ensemble import HistGradientBoostingClassifier

mode = sys.argv[1] if len(sys.argv) > 1 else "robust"
df = pd.read_pickle("base.pkl")            # change path if needed

# 1) text columns -> integer codes
cat_cols = [c for c in df.columns if str(df[c].dtype) in ("str", "category", "object", "string")]
drop = {"order_id", "customer_id", "product_id", "store_id", "returned", "is_train", "mi", "ts", "order_line_id"}
cu = [c for c in cat_cols if c not in drop]
ids = df.order_line_id.values
for c in cu:
    df[c] = pd.factorize(df[c])[0].astype(np.int16)
cu = [c for c in cu if df[c].nunique() <= 250]     # low-cardinality ones as native categoricals

# 2) historical return-rate features (past-only for train rows, all of train for test rows); promo keys excluded
keys = [k for k in F.TE_KEYS if "promo" not in k]
df = pd.concat([df, F.add_time_safe_te(df, 24, keys=keys)], axis=1)
gc.collect()

# 3) feature list: no promo, no time-growing features
time_proxy = {"cpi", "fuel_price", "fuel_surcharge", "temperature_f", "unemployment", "holiday_flag",
              "tenure_d", "prod_age_d", "store_age_d", "cust_ord_rank", "gap_prev_h", "dom"}
feats = [c for c in df.columns
         if c not in drop and not c.startswith(("k_", "fe_key")) and "promo" not in c and c not in time_proxy]

# 4) train / test split
tr = df[(df.is_train == 1) & (df.mi >= (15 if mode == "recent" else 1))]
tr = tr.sample(min(len(tr), 450_000), random_state=1)
ts = df[df.is_train == 0]

# 5) model
m = HistGradientBoostingClassifier(
    max_iter=170, learning_rate=0.07, max_leaf_nodes=48, min_samples_leaf=150,
    l2_regularization=2.0, categorical_features=[c in cu for c in feats],
    early_stopping=False, random_state=1)
m.fit(tr[feats].to_numpy(np.float32), tr.returned.values)

# 6) predict + write submission
p = m.predict_proba(ts[feats].to_numpy(np.float32))[:, 1]
pd.DataFrame({"order_line_id": ids[ts.index], "returned": p}).to_csv(f"submission_{mode}.csv", index=False)
print("saved", f"submission_{mode}.csv", len(p), "rows; mean prediction", p.mean().round(4))
