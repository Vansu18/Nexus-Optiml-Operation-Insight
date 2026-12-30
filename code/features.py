import pandas as pd, numpy as np, difflib, re

D = "/home/claude/data/"
PRIOR = 0.18


def clean_region(s):
    s = s.fillna("unknown").str.strip().str.lower().str.replace(r"[\s_]+", "-", regex=True)
    canon = s.value_counts()
    canon = canon[canon > 1500].index.tolist()          # frequent spellings = canonical
    cache = {}
    def fix(x):
        if x not in cache:
            m = difflib.get_close_matches(x, canon, n=1, cutoff=0.8)
            cache[x] = m[0] if m else x
        return cache[x]
    return s.map({v: fix(v) for v in s.unique()})


def lookup(df, key, tab, cols):
    cat = pd.Categorical(df[key], categories=tab[key].values)
    codes = cat.codes
    for c in cols:
        v = tab[c].reset_index(drop=True)
        if v.dtype == object: v = v.astype("category")
        vals = v.take(np.where(codes < 0, 0, codes)).reset_index(drop=True)
        if vals.dtype.name == "category":
            vals = vals.cat.add_categories(["na"]) if "na" not in vals.cat.categories else vals
            vals[codes < 0] = "na"
        else:
            vals = vals.astype("float64" if vals.dtype.kind == "f" else vals.dtype) if vals.dtype.kind in "fM" else vals
            if vals.dtype.kind in "fM": vals[codes < 0] = np.nan if vals.dtype.kind == "f" else pd.NaT
        df[c] = vals.values
    return df


def load_base():
    tr = pd.read_csv(D + "train.csv"); te = pd.read_csv(D + "test.csv")
    tr["is_train"] = 1; te["is_train"] = 0; te["returned"] = np.nan
    df = pd.concat([tr, te], ignore_index=True)
    del tr, te

    df["ts"] = pd.to_datetime(df.order_ts)
    mi = (df.ts.dt.year - 2023) * 12 + df.ts.dt.month
    df["mi"] = np.where(df.is_train == 1, mi.clip(1, 24), mi.clip(25, 30)).astype(np.int8)  # fix timestamp spill-over
    df["hour"] = df.ts.dt.hour; df["dow"] = df.ts.dt.dayofweek; df["dom"] = df.ts.dt.day
    df["week_start"] = (df.ts.dt.normalize() - pd.to_timedelta(df.ts.dt.dayofweek, unit="D"))

    # ---- customers: dedupe (keep most recently updated), clean region
    c = pd.read_csv(D + "customers.csv")
    c["record_updated_at"] = pd.to_datetime(c.record_updated_at)
    c = c.sort_values("record_updated_at").drop_duplicates("customer_id", keep="last")
    c["region_c"] = clean_region(c.region)
    c["country"] = c.region_c.str.split("-").str[0]
    c["signup_date"] = pd.to_datetime(c.signup_date)
    c["age_band"] = c.age_band.fillna("na").astype(str).str.strip()
    c["customer_type"] = c.customer_type.fillna("na").str.strip().str.lower()
    c = c.drop(columns=["region", "record_updated_at"]).rename(columns={"newsletter_opt_in": "nl_opt", "loyalty_tier": "tier"})
    df = lookup(df, "customer_id", c, [x for x in c.columns if x != "customer_id"])

    p = pd.read_csv(D + "products.csv")
    p["launch_date"] = pd.to_datetime(p.launch_date)
    p["vol"] = p.length_cm * p.width_cm * p.height_cm
    df = lookup(df, "product_id", p, [x for x in p.columns if x != "product_id"])

    s = pd.read_csv(D + "stores.csv").rename(columns={"channel": "st_channel", "region": "st_region", "format": "st_format"})
    s["opened_date"] = pd.to_datetime(s.opened_date)
    s["st_region"] = clean_region(s.st_region)
    df = lookup(df, "store_id", s, [x for x in s.columns if x != "store_id"])

    cal = pd.read_csv(D + "calendar.csv", parse_dates=["week_start"])
    df = lookup(df, "week_start", cal, [x for x in cal.columns if x != "week_start"])

    # ---- numeric engineered
    df["line_val"] = df.unit_price * df.quantity
    df["net_val"] = df.line_val * (1 - df.discount.fillna(0))
    df["price_ratio"] = df.unit_price / df.list_price
    df["val_share"] = df.line_val / df.order_value.replace(0, np.nan)
    df["freight_ratio"] = df.freight_cost / (df.order_value + 1)
    df["freight_per_kg"] = df.freight_cost / (df.weight_kg * df.quantity + 0.01)
    df["tot_weight"] = df.weight_kg * df.quantity
    df["density"] = df.weight_kg / (df.vol + 1)
    df["line_pos"] = df.line_no / df.items_in_order
    df["tenure_d"] = (df.ts - df.signup_date).dt.days
    df["prod_age_d"] = (df.ts - df.launch_date).dt.days
    df["store_age_d"] = (df.ts - df.opened_date).dt.days
    df["cust_region_match"] = (df.region_c == df.st_region).astype(np.int8)
    df["cust_country_match"] = (df.country == df.st_region.str.split("-").str[0]).astype(np.int8)
    df["has_coupon"] = df.coupon_code.notna().astype(np.int8)
    df["disc_na"] = df.discount.isna().astype(np.int8)
    df["log_qty"] = np.log1p(df.quantity)

    # ---- label-free frequency / order composition (train+test together is legit: no labels used)
    for k in ["customer_id", "product_id", "store_id", "supplier_code", "banner_id"]:
        df[f"cnt_{k}"] = df.groupby(k)[k].transform("size")
    g = df.groupby("order_id")
    df["ord_lines_seen"] = g.order_id.transform("size")
    df["ord_n_prod"] = g.product_id.transform("nunique")
    df["ord_val_seen"] = g.line_val.transform("sum")
    df["ord_qty"] = g.quantity.transform("sum")
    df["ord_max_price"] = g.unit_price.transform("max")
    df["ord_price_rank"] = g.unit_price.rank(pct=True)
    df["ord_cat_n"] = df.groupby(["order_id", "category"]).order_id.transform("size")
    df["ord_cat_nunique"] = g.category.transform("nunique")
    df["ord_sup_n"] = df.groupby(["order_id", "supplier_code"]).order_id.transform("size")
    df["ord_color_n"] = df.groupby(["order_id", "product_id"]).order_id.transform("size")
    df["ord_nprod_color"] = g.color.transform("nunique")
    df["ord_mean_disc"] = g.discount.transform("mean")
    df["disc_vs_ord"] = df.discount - df.ord_mean_disc
    df["cust_order_cnt"] = df.groupby("customer_id").order_id.transform("nunique")
    df["cust_prod_cnt"] = df.groupby(["customer_id", "product_id"]).order_id.transform("size")
    df["cust_cat_cnt"] = df.groupby(["customer_id", "category"]).order_id.transform("size")
    df["cust_avg_val"] = df.groupby("customer_id").line_val.transform("mean")
    df["prod_med_price"] = df.groupby("product_id").unit_price.transform("median")
    df["price_vs_prod_med"] = df.unit_price / df.prod_med_price
    df["store_med_disc"] = df.groupby("store_id").discount.transform("mean")
    df["promo_cat"] = df.promo_channel_code.astype(str) + "_" + df.channel.astype(str)

    # same customer's previous order time gap (label-free)
    d = df[["customer_id", "order_id", "ts"]].drop_duplicates(["customer_id", "order_id"]).sort_values(["customer_id", "ts"])
    d["gap_prev_h"] = d.groupby("customer_id").ts.diff().dt.total_seconds() / 3600
    d["cust_ord_rank"] = d.groupby("customer_id").cumcount()
    d = d.drop_duplicates(["customer_id", "order_id"]).set_index(["customer_id", "order_id"])
    idx = pd.MultiIndex.from_arrays([df.customer_id, df.order_id])
    df["gap_prev_h"] = d.gap_prev_h.reindex(idx).values
    df["cust_ord_rank"] = d.cust_ord_rank.reindex(idx).values

    code = lambda c: pd.factorize(df[c])[0].astype(np.int64)
    cc, pc, sc, supc, catc, prc = (code(c) for c in ["customer_id", "product_id", "store_id", "supplier_code", "category", "promo_channel_code"])
    df["fe_key_cust_cat"] = cc * 1000 + catc
    df["fe_key_store_cat"] = sc * 1000 + catc
    df["fe_key_cust_sup"] = cc * 10000 + supc
    df["fe_key_sup_promo"] = supc * 10 + prc
    df["fe_key_cat_promo"] = catc * 10 + prc
    df["fe_key_store_promo"] = sc * 10 + prc
    for c in ["customer_id", "product_id", "store_id", "supplier_code", "banner_id"]:
        df["k_" + c] = code(c)
    df = df.drop(columns=["order_ts", "coupon_code", "signup_date", "launch_date", "opened_date", "week_start", "region", "ts"], errors="ignore")
    for c in df.columns:
        if df[c].dtype == "float64": df[c] = df[c].astype("float32")
        elif df[c].dtype == object: df[c] = df[c].astype("category")
    return df


TE_KEYS = ["k_customer_id", "k_product_id", "k_store_id", "k_supplier_code", "k_banner_id",
           "fe_key_cust_cat", "fe_key_store_cat", "fe_key_cust_sup",
           "fe_key_sup_promo", "fe_key_cat_promo", "fe_key_store_promo"]


def add_time_safe_te(df, cut, keys=TE_KEYS, lag=1, k=10):
    """Historical return-rate features that only look at the past.
    rows with mi <= cut (fit rows)  : stats from months <= mi - lag   (expanding, no future)
    rows with mi  > cut (apply rows): stats from ALL fit rows (months <= cut)
    Labels of rows with mi > cut are never used."""
    fit = df[df.mi <= cut]
    out = {}
    for key in keys:
        m = fit.groupby([key, "mi"]).returned.agg(s="sum", n="count").reset_index().sort_values("mi")
        m["s"] = m.groupby(key).s.cumsum(); m["n"] = m.groupby(key).n.cumsum()
        m["mi_end"] = m.mi
        # fit rows: latest cumulative row strictly before (mi - lag + 1)
        left = df[[key, "mi"]].copy(); left["mi_q"] = np.where(df.mi <= cut, df.mi - lag + 1, cut + 1)
        left["ix"] = np.arange(len(left))
        left = left.sort_values("mi_q")
        r = pd.merge_asof(left, m[[key, "mi_end", "s", "n"]].rename(columns={"mi_end": "mi_q"}),
                          on="mi_q", by=key, allow_exact_matches=False).sort_values("ix")
        s_ = r.s.fillna(0).values; n_ = r.n.fillna(0).values
        out[f"te_{key}_n"] = n_.astype(np.float32)
        out[f"te_{key}_r"] = ((s_ + PRIOR * k) / (n_ + k)).astype(np.float32)
    return pd.DataFrame(out, index=df.index)
