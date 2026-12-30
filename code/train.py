"""Final fit on all 24 train months -> predict test. sklearn only (no LightGBM needed)."""
import pandas as pd, numpy as np, sys, features as F
from sklearn.ensemble import HistGradientBoostingClassifier
N = int(sys.argv[1]) if len(sys.argv) > 1 else 900_000
df = pd.read_pickle("/home/claude/base.pkl")
cat_cols = [c for c in df.columns if str(df[c].dtype) in ("str", "category", "object", "string")]
drop = {"order_id", "customer_id", "product_id", "store_id", "returned", "is_train", "mi", "ts", "order_line_id"}
cat_use = [c for c in cat_cols if c not in drop]
ids = df.order_line_id.values
for c in cat_use: df[c] = pd.factorize(df[c])[0].astype(np.int16)
cat_use = [c for c in cat_use if df[c].nunique() <= 250]
te = F.add_time_safe_te(df, 24)           # train rows: lagged past stats; test rows: all 24 months
df = pd.concat([df, te], axis=1)
excl = drop | {c for c in df.columns if c.startswith(("k_", "fe_key"))}
feats = [c for c in df.columns if c not in excl]
tr = df[df.is_train == 1].sample(N, random_state=0); ts = df[df.is_train == 0]
X = tr[feats].to_numpy(np.float32)
m = HistGradientBoostingClassifier(max_iter=220, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=100,
        l2_regularization=1.0, categorical_features=[c in cat_use for c in feats], early_stopping=False, random_state=0)
m.fit(X, tr.returned.values)
p = m.predict_proba(ts[feats].to_numpy(np.float32))[:, 1]
sub = pd.DataFrame({"order_line_id": ids[ts.index], "returned": p})
sample = pd.read_csv(F.D + "sample_submission.csv")
assert set(sub.order_line_id) == set(sample.order_line_id) and len(sub) == len(sample)
sub.to_csv("/mnt/user-data/outputs/submission.csv", index=False); print(sub.describe())
