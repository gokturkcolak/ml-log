"""Employee attrition: Kaggle competition pipeline (train.csv / test.csv -> submission.csv).

Paste into one notebook cell, or upload and run with `!python attrition_kaggle_v5.py`.
Accelerator: pick "GPU T4 x2". XGBoost, CatBoost and the neural net then train on the GPU;
LightGBM and the logistic regressions run on the CPU. Everything still finishes on CPU only.

What it does
- Finds train.csv, test.csv and sample_submission.csv under /kaggle/input (any folder name).
- Works out the target (the column in train that test lacks) and the id column.
- 5-fold stratified CV (seed 42), early stopping on each fold's held-out part.
- Candidates: each single model, the rank average of the top 2, top 3 and all models, and a
  stack (logistic regression on the models' z-scored out-of-fold log-odds, scored by its own CV).
  The best on out-of-fold ROC AUC goes to /kaggle/working/submission.csv.

v5 (ideas from the teammate's hybrid notebook, each behind its own switch below)
- INNER_START: the trees' starting log-odds for their *training* rows come from lr_fe models fit
  on an inner 5-fold split of the fold (warm-started from the fold's lr_fe), so they are as honest
  as the valid/test start. v4 gave the trees lr_fe's in-sample scores, which are too confident.
- "xgb_te": a second XGBoost (depth 2) that starts from lr_te's log-odds (inner-fold for training rows).
- "nn": a small residual MLP on embeddings of value tokens plus the numeric columns with learned
  sin/cos features; 2 seeds x 5 epochs per fold, best epoch by valid AUC. Uses the GPU when present.
- FULL_REFIT: each model's test prediction = 0.5 x fold average + 0.5 x a model refit on all train
  rows (trees: mean best iteration x 1.15). The neural net keeps the fold average.
- STACK_C = 0.02 (v4 used 1.0): a much more strongly regularized stack. FORCE_STACK submits it always.
- EXTRA_FE: more lr_fe / lr_te features (burnout and work-life residuals after Ridge on overtime,
  commute etc., income relative to the job level, half-unit and 50-bin keys, more income digit
  groups, overtime / burnout slopes per department, work mode and job role, dense products,
  ten more pairwise crosses, two more exact pairs, five three-way crosses). Trees get the three
  residual columns too.
Kept from v4: GLM_START (trees start from lr_fe log-odds), shallow trees, fold-safe per-value
target encodings, decimal and digit features, ADD_ORIGINAL (off by default).
"""
import os, re, gc, glob, json, time, warnings, subprocess
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier, Pool
try:
    import torch, torch.nn as nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

warnings.filterwarnings("ignore")

# ---------------- settings ----------------
INPUT_DIR = os.environ.get("ATTRITION_INPUT", "/kaggle/input")
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
N_FOLDS = 5
SEED = 42
ADD_ORIGINAL = False         # True = add employee_attrition_hr_2026.csv to training rows if it is attached as a dataset
ORIGINAL_NAME = "employee_attrition_hr_2026.csv"
MODELS = ["lr_fe", "lr_te", "lgbm", "xgb", "xgb_te", "cat", "nn"]   # drop any you don't want ("logreg" = v1 plain LR)
GLM_START = True             # trees start from lr_fe log-odds (needs "lr_fe" in MODELS)
INNER_START = True           # v5: training-row start log-odds from an inner 5-fold split (False = v4's in-sample start)
EXTRA_FE = True              # v5: teammate's extra features for lr_fe / lr_te (+3 residual columns for the trees)
FULL_REFIT = True            # v5: test = 0.5 fold average + 0.5 refit on all train rows (False = fold average, as v4)
REFIT_ITER_MULT = 1.15       # trees' refit length = mean best iteration x this
TRY_STACK = True             # also try a logistic-regression stack of all models
STACK_C = 0.02               # v5: stack regularization (v4 used 1.0)
FORCE_STACK = False          # True = always submit the stack, whatever scores best
NN_SEEDS, NN_EPOCHS = (0, 1), 5
TARGET = None                # set e.g. "attrition" to skip auto-detection
ID_COL = None                # set e.g. "id" to skip auto-detection
# ------------------------------------------

if "nn" in MODELS and not HAVE_TORCH:
    print("torch not installed: dropping the neural net"); MODELS = [m for m in MODELS if m != "nn"]
if "xgb_te" in MODELS and "lr_te" not in MODELS:
    MODELS = MODELS + ["lr_te"]   # xgb_te starts from lr_te
TREES = {"lgbm", "xgb", "xgb_te", "cat"}


def find(name):
    hits = sorted(glob.glob(os.path.join(INPUT_DIR, "**", name), recursive=True))
    return hits[0] if hits else None


def gpu_available():
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).returncode == 0
    except Exception:
        return False


def norm_cols(df):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def to_target(s):
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(int)
    m = {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
    return s.astype(str).str.strip().str.lower().map(m).astype(int)


def split_types(X):
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
    return cat, [c for c in X.columns if c not in cat]


# ---------------- load ----------------
t0 = time.time()
train_path, test_path = find("train.csv"), find("test.csv")
sub_path = find("sample_submission.csv")
assert train_path and test_path, f"train.csv / test.csv not found under {INPUT_DIR}"
print("train:", train_path, "\ntest: ", test_path, "\nsample submission:", sub_path)

train_raw = pd.read_csv(train_path)
test_raw = pd.read_csv(test_path)
orig_cols = {c.strip().lower().replace(" ", "_"): c for c in test_raw.columns}  # keep test's spelling for output
train, test = norm_cols(train_raw), norm_cols(test_raw)

id_col = (ID_COL or next((c for c in ["id", "employee_id"] if c in test), None))
target = TARGET or next(c for c in train.columns if c not in test.columns and c != id_col)
print(f"id column: {id_col}   target: {target}")

y = to_target(train[target]).values
drop = [c for c in [id_col, "employee_id", "id", target] if c]
X = train.drop(columns=[c for c in drop if c in train], errors="ignore")
X_test = test[list(X.columns)].copy()
is_orig = np.zeros(len(X), bool)

if ADD_ORIGINAL:
    op = find(ORIGINAL_NAME)
    if op:
        o = norm_cols(pd.read_csv(op))
        if target in o and all(c in o for c in X.columns):
            X = pd.concat([X, o[X.columns]], ignore_index=True)
            y = np.r_[y, to_target(o[target]).values]
            is_orig = np.r_[is_orig, np.ones(len(o), bool)]
            print(f"added {len(o)} rows from the original dataset")
        else:
            print("original dataset found but its columns don't match; not added")
    else:
        print("original dataset not attached; training on train.csv only")

cat_cols, num_cols = split_types(X)
for c in cat_cols:
    X[c] = X[c].astype(str)
    X_test[c] = X_test[c].astype(str)
print(f"rows {len(X)} (competition {int((~is_orig).sum())}), features {X.shape[1]} "
      f"({len(cat_cols)} categorical), positive rate {y.mean():.3f}")

USE_GPU = gpu_available()
print("GPU:", "yes" if USE_GPU else "no, using CPU")
print("models:", MODELS, f"| INNER_START={INNER_START} EXTRA_FE={EXTRA_FE} FULL_REFIT={FULL_REFIT} STACK_C={STACK_C}")

# category codes shared by train and test, for LightGBM and XGBoost
levels = {c: sorted(set(X[c]) | set(X_test[c])) for c in cat_cols}
def as_cat(df):
    df = df.copy()
    for c in cat_cols:
        df[c] = pd.Categorical(df[c], categories=levels[c])
    return df


# v5: residual features from the teammate's notebook (train rows fit, all rows scored)
def resid_feats(df, nf):
    need = ["overtime_hours_per_week", "manager_support_score", "commute_minutes", "perceived_ai_job_risk",
            "work_mode", "burnout_score", "work_life_balance_score", "job_level", "monthly_income"]
    if not all(c in df for c in need):
        return None
    f = lambda c: df[c].astype(float).fillna(df[c].iloc[:nf].astype(float).median()).to_numpy()
    ot, bo, wl = f("overtime_hours_per_week"), f("burnout_score"), f("work_life_balance_score")
    onsite = (df["work_mode"].astype(str) == "Onsite").astype(float).to_numpy()
    bx = np.column_stack([ot, f("manager_support_score"), f("commute_minutes"), f("perceived_ai_job_risk"), onsite])
    bo_res = bo - Ridge(alpha=10.0).fit(bx[:nf], bo[:nf]).predict(bx)
    wx = np.column_stack([ot, np.round(bo), f("commute_minutes")])
    wl_res = wl - Ridge(alpha=10.0).fit(wx[:nf], wl[:nf]).predict(wx)
    jl, inc = df["job_level"].reset_index(drop=True), pd.Series(f("monthly_income"))
    med = inc.iloc[:nf].groupby(jl.iloc[:nf]).median()
    iqr = (inc.iloc[:nf].groupby(jl.iloc[:nf]).quantile(0.75) - inc.iloc[:nf].groupby(jl.iloc[:nf]).quantile(0.25)).replace(0, 1)
    rel = ((inc - jl.map(med)) / jl.map(iqr)).fillna(0).to_numpy()
    return pd.DataFrame({"res_burnout": bo_res, "res_wlb": wl_res, "rel_income": rel})

RES = resid_feats(pd.concat([X, X_test], ignore_index=True), len(X)) if EXTRA_FE else None
if EXTRA_FE and RES is None:
    print("EXTRA_FE: some columns missing, residual features skipped")


# extra columns for the tree models only (v3): consistency flags and digit traces
def tree_extras(df):
    e = pd.DataFrame(index=df.index)
    g = lambda c: df[c].astype(float) if c in df else None
    age, twy, yac, ysp = g("age"), g("total_working_years"), g("years_at_company"), g("years_since_promotion")
    if all(a is not None for a in (age, twy, yac, ysp)):
        npc = g("num_prior_companies") if "num_prior_companies" in df else 1.0
        e["k1_twy_gt_age20"] = (twy > age - 20 + 1e-6).astype(int)
        e["k2_twy_eq_age20"] = ((twy - (age - 20)).abs() < 0.05).astype(int)
        e["k3_ysp_gt_yac"] = (ysp > yac + 1e-6).astype(int)
        e["k4_ysp_eq_yac"] = ((ysp - yac).abs() < 0.05).astype(int)
        e["k5_yac_gt_twy"] = (yac > twy + 1e-6).astype(int)
        e["k6_age20_minus_twy"] = np.clip(np.round((age - 20 - twy) * 2), -10, 90)
        e["k7_twy_minus_yac_1"] = (((twy - yac) - 1.0).abs() < 0.05).astype(int)
        e["k8_new_starter"] = ((yac <= 3) & (npc == 0) & (ysp <= 0.5)).astype(int)
    for c in num_cols:
        if not pd.api.types.is_bool_dtype(df[c]) and df[c].dtype.kind == "f":
            t = np.round(df[c].fillna(-1) * 10)
            e["dec_" + c] = (t % 10).astype(int)
    if "monthly_income" in df:
        inc = df["monthly_income"].fillna(0).astype(np.int64)
        up = inc >= 10000
        e["inc_last"] = inc % 10
        e["inc_tail"] = np.where(up, inc % 100, inc % 10) + 100 * up
        e["inc_lead3"] = np.where(up, inc // 100, inc // 10)
    return e

TREE_EXTRAS = True
Xt, Xt_test = (pd.concat([X, tree_extras(X)], axis=1), pd.concat([X_test, tree_extras(X_test)], axis=1)) \
    if TREE_EXTRAS else (X, X_test)
if RES is not None:
    Xt = pd.concat([Xt.reset_index(drop=True), RES.iloc[:len(X)].reset_index(drop=True)], axis=1)
    Xt_test = pd.concat([Xt_test.reset_index(drop=True), RES.iloc[len(X):].reset_index(drop=True)], axis=1)
print(f"tree models get {Xt.shape[1] - X.shape[1]} extra columns")
Xc, Xc_test = as_cat(Xt), as_cat(Xt_test)


# ---------------- feature engineering (lr_fe, lr_te, target encodings, nn tokens) ----------------
def build_fe():
    """Sparse design matrix and integer keys for all rows: X (incl. original) then X_test."""
    global KEY_NAMES, TOK, XCONT
    df = pd.concat([X, X_test], ignore_index=True)
    n, nf = len(df), len(X)
    nums = [c for c in num_cols if not pd.api.types.is_bool_dtype(df[c])]
    flts = [c for c in nums if df[c].dtype.kind == "f"]
    has = lambda *cs: all(c in df for c in cs)
    code = lambda a: pd.factorize(pd.Series(np.asarray(a)), sort=True)[0].astype(np.int32)
    ohe = lambda k: sparse.csr_matrix((np.ones(n, np.float32), (np.arange(n), k)), shape=(n, int(k.max()) + 1))
    t10 = {c: np.round(df[c].fillna(-1).to_numpy(np.float64) * 10).astype(np.int64) for c in flts}
    num = df[nums].fillna(df[nums].iloc[:nf].median()).to_numpy(np.float64)
    num_std = StandardScaler().fit(num[:nf]).transform(num).astype(np.float32)
    keys, parts, dense_extra = {}, [sparse.csr_matrix(num_std)], None
    def add(name, k, key=True):
        if key: keys[name] = k
        parts.append(ohe(k))
    for c in X.columns:                                  # every exact value
        add("v_" + c, code(t10[c] if c in flts else df[c].astype(str) if c in cat_cols else df[c]))
    for c in flts:                                       # integer part and first decimal (+ half units)
        add("i_" + c, code(t10[c] // 10)); add("d_" + c, code(t10[c] % 10))
        if EXTRA_FE: add("h_" + c, code(t10[c] // 5))
    if "monthly_income" in df:                           # income digit groups
        g = df["monthly_income"].fillna(0).to_numpy(np.float64).astype(np.int64); up = g >= 10000
        grp = {"inc_lead3": np.where(up, g // 100, g // 10) + 100000 * up,
               "inc_tail": np.where(up, g % 100, g % 10) + 100 * up,
               "inc_100": g // 100, "inc_1000": g // 1000, "inc_last": g % 10}
        if EXTRA_FE: grp.update(inc_50=g // 50, inc_250=g // 250)
        for nm, a in grp.items():
            add(nm, code(a))
    def qbin(v, q):
        edges = np.unique(np.nanquantile(v[:nf], np.linspace(0, 1, q + 1)[1:-1]))
        return np.searchsorted(edges, v, side="right").astype(np.int32)
    for c in nums:                                       # 20 (and 50) quantile bins
        nu = df[c].iloc[:nf].nunique()
        if nu > 30: add("b20_" + c, qbin(df[c].to_numpy(np.float64), 20))
        if EXTRA_FE and nu > 100: add("b50_" + c, qbin(df[c].to_numpy(np.float64), 50))
    col = lambda c: df[c].to_numpy(np.float64) if c in df else None
    age, twy, yac, ysp = col("age"), col("total_working_years"), col("years_at_company"), col("years_since_promotion")
    if all(a is not None for a in (age, twy, yac, ysp)):  # consistency flags from how the data was made
        npc = col("num_prior_companies") if "num_prior_companies" in df else np.ones(n)
        rules = {"k1": twy > age - 20 + 1e-6, "k2": np.abs(twy - (age - 20)) < 0.05, "k3": ysp > yac + 1e-6,
                 "k4": np.abs(ysp - yac) < 0.05, "k5": yac > twy + 1e-6,
                 "k6": np.clip(np.round((age - 20 - twy) * 2), -10, 90),
                 "k7": np.abs((twy - yac) - 1.0) < 0.05, "k8": (yac <= 3) & (npc == 0) & (ysp <= 0.5)}
        if EXTRA_FE:
            outside = np.round((twy - yac) * 10).astype(np.int64)
            rules["k9"] = np.clip(outside // 10, -5, 35)
            rules["k10"] = np.where(yac >= 0.5, np.clip(np.round(ysp / np.maximum(yac, 0.1) * 20), 0, 30), -1)
        for nm, a in rules.items(): add(nm, code(np.asarray(a).astype(np.int32)))
    spc = [c for c in ["age", "monthly_income", "total_working_years", "years_at_company", "years_since_promotion",
                       "salary_hike_pct", "commute_minutes", "overtime_hours_per_week"] if c in nums]
    if spc:                                              # splines
        v = df[spc].fillna(df[spc].iloc[:nf].median()).to_numpy(np.float64)
        sp = SplineTransformer(n_knots=6, degree=3, knots="quantile", include_bias=False).fit(v[:nf])
        s = sp.transform(v)
        parts.append(sparse.csr_matrix(StandardScaler().fit(s[:nf]).transform(s).astype(np.float32)))

    if EXTRA_FE:                                         # v5: teammate's extra features
        if RES is not None:
            for c in RES.columns: add(c + "_q24", qbin(RES[c].to_numpy(), 24))
        if has("manager_support_score", "engagement_score"):
            add("fark_se", code(np.clip(np.round((col("manager_support_score") - col("engagement_score")) * 2), -16, 16)))
        z = lambda a: ((a - a[:nf].mean()) / (a[:nf].std() + 1e-7)).astype(np.float32)
        prods = []
        if has("burnout_score", "engagement_score"): prods.append(z(col("burnout_score")) * z(col("engagement_score")))
        for a, b in [("burnout_score", "overtime_hours_per_week"), ("work_life_balance_score", "overtime_hours_per_week"),
                     ("salary_hike_pct", "performance_rating"), ("years_since_promotion", "engagement_score"),
                     ("last_review_score", "engagement_score")]:
            if has(a, b): prods.append(col(a) * col(b))
        if RES is not None: prods += [RES[c].to_numpy() for c in RES.columns]
        if prods:
            d = np.column_stack(prods)
            dense_extra = StandardScaler().fit(d[:nf]).transform(d).astype(np.float32)
            parts.append(sparse.csr_matrix(dense_extra))
        def slope(vals, grp_col):                        # one column per group: vals inside the group, 0 elsewhere
            gv = df[grp_col].astype(str).to_numpy()
            for gname in sorted(set(gv[:nf])):
                idx = np.flatnonzero(gv == gname)
                parts.append(sparse.csr_matrix((vals[idx], (idx, np.zeros(len(idx), np.int32))), shape=(n, 1)))
        if has("overtime_hours_per_week", "department"):
            ot = col("overtime_hours_per_week")
            slope(z(ot), "department")
            slope((np.clip(ot - np.quantile(ot[:nf], 0.75), 0, None) / (ot[:nf].std() + 1e-7)).astype(np.float32), "department")
        if has("burnout_score", "work_mode"): slope(z(col("burnout_score")), "work_mode")
        if has("work_life_balance_score", "work_mode"):
            wl = col("work_life_balance_score")
            slope((np.clip(np.quantile(wl[:nf], 0.25) - wl, 0, None) / (wl[:nf].std() + 1e-7)).astype(np.float32), "work_mode")
        if has("burnout_score", "job_role"): slope(z(col("burnout_score")), "job_role")

    def coarse(c):
        if c in flts: return keys["i_" + c]
        if c in cat_cols or df[c].iloc[:nf].nunique() <= 30: return keys["v_" + c]
        return qbin(df[c].to_numpy(np.float64), 10)
    pairs = [("engagement_score", "performance_rating"), ("salary_hike_pct", "engagement_score"),
             ("manager_support_score", "engagement_score"), ("overtime_hours_per_week", "work_life_balance_score"),
             ("overtime_hours_per_week", "department"), ("burnout_score", "work_life_balance_score"),
             ("burnout_score", "work_mode"), ("manager_support_score", "performance_rating"),
             ("overtime_hours_per_week", "job_role"), ("work_life_balance_score", "work_mode"),
             ("salary_hike_pct", "department"), ("salary_hike_pct", "job_role")]
    if EXTRA_FE:
        pairs += [("burnout_score", "engagement_score"), ("burnout_score", "overtime_hours_per_week"),
                  ("years_since_promotion", "salary_hike_pct"), ("years_since_promotion", "engagement_score"),
                  ("department", "work_mode"), ("department", "job_role"), ("job_level", "stock_option_level"),
                  ("job_level", "monthly_income"), ("work_mode", "commute_minutes"),
                  ("perceived_ai_job_risk", "uses_ai_tools_at_work")]
    cross = lambda ka, kb: code(ka.astype(np.int64) * (int(kb.max()) + 1) + kb)
    for a, b in pairs:                                   # coarse pairwise crosses
        if has(a, b): add(f"p_{a}_{b}", cross(coarse(a), coarse(b)))
    exact = [("engagement_score", "performance_rating"), ("overtime_hours_per_week", "work_life_balance_score"),
             ("engagement_score", "salary_hike_pct"), ("job_level", "stock_option_level")]
    if EXTRA_FE: exact += [("work_life_balance_score", "work_mode"), ("burnout_score", "work_mode")]
    for a, b in exact:                                   # exact crosses (keys for lr_te only with EXTRA_FE)
        if has(a, b): add(f"p_ex_{a}_{b}", cross(keys["v_" + a], keys["v_" + b]), key=EXTRA_FE)
    if EXTRA_FE and has("job_level", "perceived_ai_job_risk", "uses_ai_tools_at_work", "engagement_score",
                        "performance_rating", "salary_hike_pct", "work_mode", "overtime_hours_per_week",
                        "business_travel_days_per_year", "burnout_score", "training_hours"):
        dg = lambda c, cuts: np.digitize(col(c), cuts).astype(np.int64)
        ai_b, ot_b = dg("perceived_ai_job_risk", [4.0, 7.0]), dg("overtime_hours_per_week", [4.0, 8.0, 15.0])
        bo_b, eng_b = dg("burnout_score", [4.0, 6.0, 8.0]), dg("engagement_score", [4.0, 7.0])
        tr_b, bt_b = dg("training_hours", [19.5, 29.5]), dg("business_travel_days_per_year", [9.5, 14.5])
        sh_b = dg("salary_hike_pct", [8.0, 12.0, 16.0])
        v = lambda c: keys["v_" + c].astype(np.int64)
        trip = {"p_u1": v("job_level") * 10 + ai_b * 3 + v("uses_ai_tools_at_work"),
                "p_u2": coarse("engagement_score").astype(np.int64) * 30 + v("performance_rating") * 5 + sh_b,
                "p_u3": v("work_mode") * 20 + ot_b * 4 + bt_b,
                "p_u4": v("performance_rating") * 20 + bo_b * 4 + tr_b,
                "p_u5": bo_b * 20 + eng_b * 5 + ot_b}
        for nm, a in trip.items(): add(nm, code(a))     # three-way crosses

    M = sparse.hstack(parts).tocsr()
    KEY_NAMES = list(keys)
    K = np.column_stack(list(keys.values()))
    # neural-net inputs: tokens of the single-column keys (skip exact values with > 300 levels)
    tok_names = [k for k in keys if (k.startswith(("v_", "i_", "d_", "inc_")) or re.fullmatch(r"k\d+", k))
                 and not (k.startswith("v_") and keys[k].max() > 300)]
    off, toks = 1, []
    for k in tok_names:
        toks.append(keys[k].astype(np.int64) + off); off += int(keys[k].max()) + 1
    TOK = (np.column_stack(toks), off)
    cont = num_std if dense_extra is None else np.hstack([num_std, dense_extra])
    XCONT = np.clip(cont, -8, 8).astype(np.float32)
    dummies = pd.get_dummies(df[cat_cols], dtype=np.float32).to_numpy(np.float32)
    return M[:nf], M[nf:], K, dummies

if set(MODELS) - {"logreg"}:
    FE_tr, FE_te, KEYS, CAT_OHE = build_fe()
    N_KEY = KEYS.max(axis=0) + 1
    FREQ = np.column_stack([np.log1p(np.bincount(KEYS[:, j], minlength=N_KEY[j]))[KEYS[:, j]]
                            for j in range(KEYS.shape[1])]).astype(np.float32)
    TE_ROWS = np.arange(len(X), len(X) + len(X_test))
    print(f"engineered features: {FE_tr.shape[1]} sparse columns, {KEYS.shape[1]} keys, "
          f"{TOK[0].shape[1]} nn tokens  ({time.time()-t0:.0f}s)")
    gc.collect()

def target_enc(fit_i, eval_i, sm=20.0):
    """Smoothed log-odds of the target per key value, learned on fit_i, looked up for eval_i."""
    prior = float(y[fit_i].mean())
    out = np.empty((len(eval_i), KEYS.shape[1]), np.float32)
    for j in range(KEYS.shape[1]):
        c = KEYS[:, j]
        r = (np.bincount(c[fit_i], weights=y[fit_i], minlength=N_KEY[j]) + sm * prior) / \
            (np.bincount(c[fit_i], minlength=N_KEY[j]) + sm)
        r = np.clip(r, 1e-6, 1 - 1e-6)
        out[:, j] = np.log(r / (1 - r))[c[eval_i]]
    return out


# ---------------- models ----------------
# Every model returns log-odds. `key` is the fold number, or "full" for the refit on all train
# rows (then va is None and only test predictions come back). Per-fold pieces are cached.
CACHE = {}
seed_of = lambda key, base: base + key if key != "full" else base + 777
inner_split = lambda tr, seed: list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(tr)), y[tr]))

def fold_te(key, tr, va):
    """Target encodings: inner out-of-fold for the training rows, fit on all of tr for valid/test."""
    if ("te", key) not in CACHE:
        splits = inner_split(tr, seed_of(key, 100))
        z_tr = np.empty((len(tr), KEYS.shape[1]), np.float32)
        for a_, b_ in splits:
            z_tr[b_] = target_enc(tr[a_], tr[b_])
        CACHE[("te", key)] = (z_tr, None if va is None else target_enc(tr, va), target_enc(tr, TE_ROWS), splits)
    return CACHE[("te", key)]

def lr_fe_model(rows, start=None):
    m = LogisticRegression(C=0.003, max_iter=350, solver="lbfgs", tol=1e-4, warm_start=start is not None)
    if start is not None:
        m.coef_, m.intercept_ = start.coef_.copy(), start.intercept_.copy()
    return m.fit(FE_tr[rows], y[rows])

def lrfe(key, tr, va):
    """lr_fe fit on tr: (model, valid log-odds, test log-odds)."""
    if ("lrfe", key) not in CACHE:
        m = lr_fe_model(tr)
        CACHE[("lrfe", key)] = (m, None if va is None else m.decision_function(FE_tr[va]), m.decision_function(FE_te))
    return CACHE[("lrfe", key)]

def glm_start(key, tr, va):
    """Trees' starting log-odds (train, valid, test) from lr_fe; train rows inner-fold if INNER_START."""
    if ("start", key) not in CACHE:
        if "lr_fe" in MODELS and GLM_START:
            m, s_va, s_te = lrfe(key, tr, va)
            if INNER_START:
                s_tr = np.zeros(len(tr))
                for a_, b_ in inner_split(tr, seed_of(key, 50)):
                    s_tr[b_] = lr_fe_model(tr[a_], start=m).decision_function(FE_tr[tr[b_]])
            else:
                s_tr = m.decision_function(FE_tr[tr])
            CACHE[("start", key)] = (s_tr, s_va, s_te)
        else:
            CACHE[("start", key)] = (np.zeros(len(tr)), None if va is None else np.zeros(len(va)), np.zeros(len(X_test)))
    return CACHE[("start", key)]

def lrte(key, tr, va):
    """lr_te fit on tr: (inner-fold train log-odds or None, valid log-odds, test log-odds)."""
    if ("lrte", key) not in CACHE:
        z_tr, z_va, z_te, splits = fold_te(key, tr, va)
        mk = lambda z, rows: np.hstack([z, FREQ[rows], CAT_OHE[rows]])
        A = mk(z_tr, tr)
        mu, sd = A.mean(0), A.std(0) + 1e-7
        A = (A - mu) / sd
        m = LogisticRegression(C=0.05, max_iter=200, solver="lbfgs", tol=1e-4).fit(A, y[tr])
        f = lambda B: m.decision_function((B - mu) / sd)
        s_tr = None
        if "xgb_te" in MODELS:          # start for xgb_te: inner-fold log-odds on the same inner split
            s_tr = np.zeros(len(tr))
            for a_, b_ in splits:
                s_tr[b_] = LogisticRegression(C=0.05, max_iter=150, solver="lbfgs", tol=1e-4) \
                    .fit(A[a_], y[tr[a_]]).decision_function(A[b_])
        CACHE[("lrte", key)] = (s_tr, None if va is None else f(mk(z_va, va)), f(mk(z_te, TE_ROWS)))
    return CACHE[("lrte", key)]

def tree_frames(key, tr, va):
    z_tr, z_va, z_te, _ = fold_te(key, tr, va)
    keep = [j for j, k in enumerate(KEY_NAMES) if not k.startswith("p_")]
    cols = ["te_" + KEY_NAMES[j] for j in keep]
    add = lambda base, z: pd.concat([base.reset_index(drop=True), pd.DataFrame(z[:, keep], columns=cols)], axis=1)
    return add(Xc.iloc[tr], z_tr), None if va is None else add(Xc.iloc[va], z_va), add(Xc_test, z_te)

XGB_PARAMS = {
    "xgb": dict(learning_rate=0.05, max_depth=3, min_child_weight=20, subsample=0.8, colsample_bytree=0.7,
                reg_lambda=5.0, random_state=SEED),
    "xgb_te": dict(learning_rate=0.035, max_depth=2, min_child_weight=30, subsample=0.8, colsample_bytree=0.45,
                   reg_lambda=5.0, random_state=101)}

if HAVE_TORCH and "nn" in MODELS:
    class TokenMLP(nn.Module):
        def __init__(self, vocab, n_tok, n_num, d_emb=16, hid=320, drop=0.15):
            super().__init__()
            self.emb = nn.Embedding(vocab, d_emb)
            nn.init.normal_(self.emb.weight, std=0.02)
            self.freq = nn.Parameter(torch.randn(n_num) * 1.2)
            self.inp = nn.Sequential(nn.Linear(n_tok * d_emb + n_num * 3, hid), nn.LayerNorm(hid), nn.SiLU())
            blk = lambda: nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(drop), nn.Linear(hid, hid))
            self.b1, self.b2 = blk(), blk()
            self.out = nn.Sequential(nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(drop), nn.Linear(hid, 1))

        def forward(self, t, x):
            ang = x * self.freq.unsqueeze(0)
            h = self.inp(torch.cat([self.emb(t).flatten(1), x, torch.sin(ang), torch.cos(ang)], 1))
            h = h + self.b1(h)
            h = h + self.b2(h)
            return self.out(h).squeeze(1)

    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("neural net on", DEV)
    TOK_T = torch.tensor(TOK[0], dtype=torch.long, device=DEV)    # rows: train (incl. original) then test
    XC_T = torch.tensor(XCONT, dtype=torch.float32, device=DEV)
    Y_T = torch.tensor(y, dtype=torch.float32, device=DEV)

    def nn_fit(key, tr, va):
        at = torch.tensor(tr, dtype=torch.long, device=DEV)
        te_rows = torch.tensor(TE_ROWS, dtype=torch.long, device=DEV)
        bs = int(min(2048, max(256, len(tr) // 32)))   # 2048 on big data, smaller batches on small data
        steps = max(len(tr) // bs, 1)
        def score(model, rows):
            model.eval()
            with torch.no_grad():
                return torch.cat([model(TOK_T[rows[j:j + 16384]], XC_T[rows[j:j + 16384]])
                                  for j in range(0, len(rows), 16384)]).float().cpu().numpy()
        bt = torch.tensor(va, dtype=torch.long, device=DEV)
        va_avg, te_avg = np.zeros(len(va)), np.zeros(len(TE_ROWS))
        for sd in NN_SEEDS:
            torch.manual_seed(SEED + 10 * key + sd)
            model = TokenMLP(TOK[1], TOK[0].shape[1], XCONT.shape[1]).to(DEV)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=NN_EPOCHS * steps, pct_start=0.15)
            best = (-1.0, None, None)
            for _ in range(NN_EPOCHS):
                model.train()
                perm = at[torch.randperm(len(at), device=DEV)]
                for s in range(0, steps * bs, bs):
                    ix = perm[s:s + bs]
                    loss = nn.functional.binary_cross_entropy_with_logits(model(TOK_T[ix], XC_T[ix]), Y_T[ix])
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sch.step()
                vz = score(model, bt)
                auc = roc_auc_score(y[va], vz)
                if auc > best[0]:
                    best = (auc, vz, score(model, te_rows))
            va_avg += best[1] / len(NN_SEEDS); te_avg += best[2] / len(NN_SEEDS)
            del model, opt, sch
        return va_avg, te_avg

def fit_predict(name, key, tr, va, n_iter=None):
    """Fit on rows tr (early stopping on va); with va None, refit for n_iter rounds.
    Returns (valid log-odds or None, test log-odds, best iteration or None)."""
    full = va is None
    if name == "logreg":
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols)])
        m = Pipeline([("pre", pre), ("lr", LogisticRegression(C=0.03, max_iter=3000))]).fit(X.iloc[tr], y[tr])
        return (None if full else m.decision_function(X.iloc[va])), m.decision_function(X_test), None
    if name == "lr_fe":
        _, m_va, m_te = lrfe(key, tr, va)
        return m_va, m_te, None
    if name == "lr_te":
        _, m_va, m_te = lrte(key, tr, va)
        return m_va, m_te, None
    if name == "nn":
        if full: return None, None, None
        va_z, te_z = nn_fit(key, tr, va)
        return va_z, te_z, None
    s_tr, s_va, s_te = lrte(key, tr, va) if name == "xgb_te" else glm_start(key, tr, va)
    if name == "lgbm":
        A, V, T = tree_frames(key, tr, va)
        params = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=4, max_depth=-1,
                      min_child_samples=200, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
                      lambda_l2=10.0, seed=SEED, verbose=-1)
        dtr = lgb.Dataset(A, y[tr], init_score=s_tr)
        if full:
            bst = lgb.train(params, dtr, n_iter)
            return None, s_te + bst.predict(T, raw_score=True), None
        dva = lgb.Dataset(V, y[va], init_score=s_va, reference=dtr)
        bst = lgb.train(params, dtr, 8000, valid_sets=[dva], callbacks=[lgb.early_stopping(300, verbose=False)])
        it = bst.best_iteration
        return (s_va + bst.predict(V, raw_score=True, num_iteration=it),
                s_te + bst.predict(T, raw_score=True, num_iteration=it), it)
    if name in ("xgb", "xgb_te"):
        A, V, T = tree_frames(key, tr, va)
        common = dict(tree_method="hist", device="cuda" if USE_GPU else "cpu", enable_categorical=True,
                      **XGB_PARAMS[name])
        if full:
            m = xgb.XGBClassifier(n_estimators=n_iter, **common)
            m.fit(A, y[tr], base_margin=s_tr, verbose=False)
            return None, m.predict(T, base_margin=s_te, output_margin=True), None
        m = xgb.XGBClassifier(n_estimators=6000, eval_metric="auc", early_stopping_rounds=200, **common)
        m.fit(A, y[tr], base_margin=s_tr, eval_set=[(V, y[va])], base_margin_eval_set=[s_va], verbose=False)
        return (m.predict(V, base_margin=s_va, output_margin=True),
                m.predict(T, base_margin=s_te, output_margin=True), m.best_iteration + 1)
    if name == "cat":
        # CatBoost keeps its own view (raw columns + extras) and builds its own encodings
        p = dict(learning_rate=0.08, depth=4, l2_leaf_reg=5, random_seed=SEED, verbose=0, allow_writing_files=False)
        p.update(task_type="GPU", devices="0") if USE_GPU else p.update(thread_count=-1)
        if full:
            m = CatBoostClassifier(iterations=n_iter, **p)
            m.fit(Pool(Xt.iloc[tr], y[tr], cat_features=cat_cols, baseline=s_tr))
            return None, m.predict(Pool(Xt_test, cat_features=cat_cols, baseline=s_te), prediction_type="RawFormulaVal"), None
        m = CatBoostClassifier(iterations=3000, eval_metric="AUC", od_type="Iter", od_wait=200, **p)
        m.fit(Pool(Xt.iloc[tr], y[tr], cat_features=cat_cols, baseline=s_tr),
              eval_set=Pool(Xt.iloc[va], y[va], cat_features=cat_cols, baseline=s_va), use_best_model=True)
        return (m.predict(Pool(Xt.iloc[va], cat_features=cat_cols, baseline=s_va), prediction_type="RawFormulaVal"),
                m.predict(Pool(Xt_test, cat_features=cat_cols, baseline=s_te), prediction_type="RawFormulaVal"),
                m.get_best_iteration() + 1)
    raise ValueError(name)

# ---------------- cross-validation ----------------
# Folds are made on competition rows only; original rows always stay in training,
# so the scores reflect the synthetic data the leaderboard uses.
comp_idx = np.where(~is_orig)[0]
orig_idx = np.where(is_orig)[0]
skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
oof = {m: np.zeros(len(X)) for m in MODELS}
test_pred = {m: np.zeros(len(X_test)) for m in MODELS}
iters = {m: [] for m in MODELS}
for f, (a, b) in enumerate(skf.split(comp_idx, y[comp_idx])):
    tr, va = np.r_[comp_idx[a], orig_idx], comp_idx[b]
    line = []
    for m in MODELS:
        pv, pt, it = fit_predict(m, f, tr, va)
        oof[m][va] = pv
        test_pred[m] += pt / N_FOLDS
        if it: iters[m].append(it)
        line.append(f"{m}={roc_auc_score(y[va], pv):.4f}")
    for k in [k for k in CACHE if k[1] == f]: del CACHE[k]
    gc.collect()
    print(f"fold {f+1}/{N_FOLDS}  " + "  ".join(line) + f"  ({time.time()-t0:.0f}s)", flush=True)

# ---------------- refit on all train rows ----------------
if FULL_REFIT:
    all_rows = np.arange(len(X))
    for m in MODELS:
        n_it = max(int(np.mean(iters[m]) * REFIT_ITER_MULT), 10) if iters[m] else None
        _, pt, _ = fit_predict(m, "full", all_rows, None, n_iter=n_it)
        if pt is not None:
            test_pred[m] = 0.5 * test_pred[m] + 0.5 * pt
            print(f"refit {m}" + (f" ({n_it} rounds)" if n_it else "") + f"  ({time.time()-t0:.0f}s)", flush=True)
    CACHE.clear(); gc.collect()

yc = y[comp_idx]
score = {m: roc_auc_score(yc, oof[m][comp_idx]) for m in MODELS}
ranked = sorted(MODELS, key=lambda m: -score[m])
cands = {m: [m] for m in MODELS}
for k in sorted({2, 3, len(ranked)}):
    if 1 < k <= len(ranked):
        cands["avg(" + "+".join(ranked[:k]) + ")"] = ranked[:k]
# average ranks, not raw log-odds, so models on different scales mix fairly
rk = lambda a: pd.Series(a).rank(pct=True).values
cand_score = {n: roc_auc_score(yc, np.mean([rk(oof[m][comp_idx]) for m in ms], 0)) for n, ms in cands.items()}

# stack: logistic regression on z-scored out-of-fold log-odds
stack_test, stack_name = None, None
if TRY_STACK and len(MODELS) > 1:
    L = np.column_stack([oof[m][comp_idx] for m in MODELS])
    LT = np.column_stack([test_pred[m] for m in MODELS])
    mu, sd = L.mean(0), L.std(0) + 1e-9
    Z, ZT = (L - mu) / sd, (LT - mu) / sd
    st_oof = np.zeros(len(yc))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(Z, yc):
        st_oof[b] = LogisticRegression(C=STACK_C, max_iter=2000).fit(Z[a], yc[a]).decision_function(Z[b])
    stack_name = "stack(" + "+".join(MODELS) + ")"
    cand_score[stack_name] = roc_auc_score(yc, st_oof)
    st = LogisticRegression(C=STACK_C, max_iter=2000).fit(Z, yc)
    print("stack weights:", dict(zip(MODELS, np.round(st.coef_[0], 3))))
    stack_test = 1 / (1 + np.exp(-st.decision_function(ZT)))
print("\nout-of-fold ROC AUC on competition rows:")
for n in sorted(cand_score, key=lambda n: -cand_score[n]):
    print(f"  {n:<28} {cand_score[n]:.5f}")
best = stack_name if (FORCE_STACK and stack_name) else max(cand_score, key=cand_score.get)
if best.startswith("stack("):
    p_test = stack_test
else:
    members = cands[best]
    one = members[0]
    p_test = 1 / (1 + np.exp(-test_pred[one])) \
        if len(members) == 1 else np.mean([rk(test_pred[m]) for m in members], 0)
print("chosen:", best + ("  (FORCE_STACK)" if FORCE_STACK and stack_name else ""))

# ---------------- submission ----------------
if sub_path:
    sub = pd.read_csv(sub_path)
    tcol = sub.columns[-1]
    if not pd.api.types.is_numeric_dtype(sub[tcol]):
        # text labels wanted (e.g. Yes/No): flag the same share as the training positive rate
        thr = np.quantile(p_test, 1 - y.mean())
        lab = train[target].astype(str).str.strip()
        pos = next((v for v in lab.unique() if v.lower() in ("yes", "true", "1")), "Yes")
        neg = next((v for v in lab.unique() if v != pos), "No")
        sub[tcol] = np.where(p_test >= thr, pos, neg)
    else:
        sub[tcol] = p_test
    id_sub = sub.columns[0]
    if id_col and id_sub.strip().lower().replace(" ", "_") == id_col:
        sub[id_sub] = test[id_col].values
else:
    sub = pd.DataFrame({orig_cols.get(id_col, "id"): test[id_col].values if id_col else np.arange(len(test)),
                        target: p_test})
sub.to_csv(os.path.join(OUT_DIR, "submission.csv"), index=False)
pd.DataFrame({m: oof[m] for m in MODELS}).assign(target=y, original=is_orig).to_csv(
    os.path.join(OUT_DIR, "oof_predictions.csv"), index=False)
json.dump({"chosen": best, "oof_auc": cand_score, "gpu": USE_GPU, "rows": int(len(X)),
           "settings": dict(INNER_START=INNER_START, EXTRA_FE=EXTRA_FE, FULL_REFIT=FULL_REFIT, STACK_C=STACK_C,
                            GLM_START=GLM_START, ADD_ORIGINAL=ADD_ORIGINAL, MODELS=MODELS),
           "best_iterations": {m: v for m, v in iters.items() if v}},
          open(os.path.join(OUT_DIR, "cv_scores.json"), "w"), indent=1)
print(f"\nwrote {OUT_DIR}/submission.csv ({len(sub)} rows) in {time.time()-t0:.0f}s")
print(sub.head())
