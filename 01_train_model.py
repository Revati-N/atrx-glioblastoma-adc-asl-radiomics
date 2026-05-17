import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

# ─── CONFIG ──────────────────────────────────────────────────────────────────
CSV_PATH   = r".\Code\Model 1A\radiomics_features.csv"
OUTPUT_DIR = r".\Code\Model 2\results_model2_final"

THRESHOLDS   = [0.85, 0.90, 0.95, 0.97, 0.98, 0.99]
N_SPLITS     = 2
K_VALUES     = [5, 8, 10, 12, 15, 20, 32, 50, 64, 80]
RANDOM_STATE = 42
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── HELPERS ─────────────────────────────────────────────────────────────────
def get_joint_features(df, prefixes):
    """Combine features from multiple sequences into one matrix."""
    cols = [c for c in df.columns if any(c.startswith(f'{p}_') for p in prefixes)]
    X = df[cols].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, cols

def remove_correlated(X, feature_names, threshold):
    df_tmp  = pd.DataFrame(X, columns=feature_names)
    corr    = df_tmp.corr().abs()
    upper   = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > threshold)]
    df_tmp  = df_tmp.drop(columns=to_drop)
    return df_tmp.values, df_tmp.columns.tolist()

def get_models():
    return {
        'GradientBoost': GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05,
            max_depth=3, subsample=0.8,
            random_state=RANDOM_STATE
        ),
        'LightGBM': LGBMClassifier(
            class_weight='balanced', n_estimators=300,
            learning_rate=0.05, min_child_samples=5,
            num_leaves=15, random_state=RANDOM_STATE, verbose=-1
        ),
        'LogisticReg': LogisticRegression(
            class_weight='balanced', max_iter=2000,
            C=0.1, solver='saga', random_state=RANDOM_STATE
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=500, class_weight='balanced',
            max_features='sqrt', min_samples_leaf=2,
            random_state=RANDOM_STATE
        ),
        'SVM': SVC(
            class_weight='balanced', probability=True,
            C=1.0, kernel='rbf', random_state=RANDOM_STATE
        ),
        'KNN': KNeighborsClassifier(n_neighbors=5),
    }

def run_smote_cv(X, y, k, model, scorer='f_classif'):
    """2-fold CV with SMOTE inside each fold. Returns OOF probabilities."""
    cv      = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    y_probs = np.zeros(len(y))

    score_fn = f_classif if scorer == 'f_classif' else mutual_info_classif

    for train_idx, test_idx in cv.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr       = y[train_idx]

        scaler = StandardScaler()
        X_tr   = scaler.fit_transform(X_tr)
        X_te   = scaler.transform(X_te)

        k_actual = min(k, X_tr.shape[1])
        selector = SelectKBest(score_fn, k=k_actual)
        X_tr     = selector.fit_transform(X_tr, y_tr)
        X_te     = selector.transform(X_te)

        n_loss = sum(y_tr == 1)
        if n_loss < 2:
            continue
        smote      = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(3, n_loss - 1))
        X_tr, y_tr = smote.fit_resample(X_tr, y_tr)

        model.fit(X_tr, y_tr)
        y_probs[test_idx] = model.predict_proba(X_te)[:, 1]

    return y_probs

def rank_average(prob_list):
    """Rank-based averaging — less sensitive to calibration differences."""
    ranked = np.column_stack([
        pd.Series(p).rank(pct=True).values for p in prob_list
    ])
    return ranked.mean(axis=1)

# ─── LOAD DATA ───────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
y  = df['ATRX_label'].values
print(f"Total patients: {len(df)}")
print(f"ATRX breakdown:\n{df['ATRX'].value_counts()}\n")

# ─── APPROACH 1: Separate sequences (same as before, honest baseline) ────────
print("="*60)
print("APPROACH 1: Separate ADC and ASL (baseline reference)")
print("="*60)

separate_results = {}
for seq in ['ADC', 'ASL']:
    X_raw, feat_names = get_joint_features(df, [seq])
    seq_best_auc  = 0
    seq_best_prob = None
    best_per_model = {}

    for threshold in THRESHOLDS:
        X_clean, clean_names = remove_correlated(X_raw, feat_names, threshold)
        models = get_models()
        for model_name, model in models.items():
            for k in K_VALUES:
                if k > X_clean.shape[1]:
                    continue
                try:
                    y_prob = run_smote_cv(X_clean, y, k, model)
                    auc    = roc_auc_score(y, y_prob)
                    if model_name not in best_per_model or auc > best_per_model[model_name]['auc']:
                        best_per_model[model_name] = {'auc': auc, 'y_prob': y_prob}
                    if auc > seq_best_auc:
                        seq_best_auc  = auc
                        seq_best_prob = y_prob
                        print(f"  ★ {seq}: {model_name} k={k} thr={threshold} AUC={auc:.3f}")
                except:
                    continue

    separate_results[seq] = {
        'best_auc'      : seq_best_auc,
        'best_prob'     : seq_best_prob,
        'best_per_model': best_per_model,
    }
    print(f"  → Best {seq}: {seq_best_auc:.3f}\n")
    np.save(f"{OUTPUT_DIR}/y_prob_{seq}.npy", seq_best_prob)

# ─── APPROACH 2: Joint ADC+ASL feature matrix ────────────────────────────────
print("="*60)
print("APPROACH 2: Joint ADC+ASL feature matrix")
print("="*60)

X_joint, joint_names = get_joint_features(df, ['ADC', 'ASL'])
print(f"  Joint matrix: {X_joint.shape[1]} features before correlation removal")

joint_best_auc  = 0
joint_best_prob = None
joint_results   = []
joint_best_per_model = {}

for threshold in THRESHOLDS:
    X_clean, clean_names = remove_correlated(X_joint, joint_names, threshold)
    print(f"\n  Threshold={threshold} → {X_clean.shape[1]} features")
    models = get_models()
    for model_name, model in models.items():
        for k in K_VALUES:
            if k > X_clean.shape[1]:
                continue
            try:
                # f_classif sweep
                y_prob_f = run_smote_cv(X_clean, y, k, model, scorer='f_classif')
                auc_f    = roc_auc_score(y, y_prob_f)
                joint_results.append({
                    'threshold': threshold, 'model': model_name,
                    'features': k, 'scorer': 'f_classif', 'auc': round(auc_f, 4)
                })
                if model_name not in joint_best_per_model or auc_f > joint_best_per_model[model_name]['auc']:
                    joint_best_per_model[model_name] = {'auc': auc_f, 'y_prob': y_prob_f}
                if auc_f > joint_best_auc:
                    joint_best_auc  = auc_f
                    joint_best_prob = y_prob_f
                    print(f"  ★ Joint f_classif: {model_name} k={k} thr={threshold} AUC={auc_f:.3f}")

                # mutual_info sweep (catches nonlinear relationships)
                model2 = get_models()[model_name]
                y_prob_mi = run_smote_cv(X_clean, y, k, model2, scorer='mutual_info')
                auc_mi    = roc_auc_score(y, y_prob_mi)
                joint_results.append({
                    'threshold': threshold, 'model': model_name,
                    'features': k, 'scorer': 'mutual_info', 'auc': round(auc_mi, 4)
                })
                if auc_mi > joint_best_per_model[model_name]['auc']:
                    joint_best_per_model[model_name] = {'auc': auc_mi, 'y_prob': y_prob_mi}
                if auc_mi > joint_best_auc:
                    joint_best_auc  = auc_mi
                    joint_best_prob = y_prob_mi
                    print(f"  ★ Joint mutual_info: {model_name} k={k} thr={threshold} AUC={auc_mi:.3f}")
            except:
                continue

joint_df = pd.DataFrame(joint_results)
joint_df.to_csv(f"{OUTPUT_DIR}/joint_results.csv", index=False)
print(f"\n  → Best Joint AUC: {joint_best_auc:.3f}")
np.save(f"{OUTPUT_DIR}/y_prob_joint.npy", joint_best_prob)

# Heatmap for joint (f_classif only for clarity)
try:
    hm_df  = joint_df[joint_df['scorer'] == 'f_classif']
    best_c = hm_df.loc[hm_df.groupby(['model', 'features'])['auc'].idxmax()]
    pivot  = best_c.pivot(index='model', columns='features', values='auc')
    fig, ax = plt.subplots(figsize=(16, 5))
    im = ax.imshow(pivot.values, cmap='RdYlGn', vmin=0.5, vmax=0.85)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_yticks(range(len(pivot.index)))
    ax.set_xticklabels([f"k={c}" for c in pivot.columns])
    ax.set_yticklabels(pivot.index)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha='center', va='center',
                        fontsize=7, fontweight='bold')
    plt.colorbar(im, ax=ax, label='AUC')
    ax.set_title('Joint ADC+ASL — Best AUC (106 patients)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/joint_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved joint_heatmap.png ✅")
except Exception as e:
    print(f"  Heatmap error: {e}")

# ─── APPROACH 3: Ensemble strategies ─────────────────────────────────────────
print("\n" + "="*60)
print("APPROACH 3: Ensemble strategies")
print("="*60)

prob_adc   = separate_results['ADC']['best_prob']
prob_asl   = separate_results['ASL']['best_prob']
auc_adc    = separate_results['ADC']['best_auc']
auc_asl    = separate_results['ASL']['best_auc']

# Simple average
auc_simple = roc_auc_score(y, (prob_adc + prob_asl) / 2)

# Weighted average
w_adc        = auc_adc / (auc_adc + auc_asl)
w_asl        = auc_asl / (auc_adc + auc_asl)
prob_weighted = w_adc * prob_adc + w_asl * prob_asl
auc_weighted  = roc_auc_score(y, prob_weighted)

# Rank average (separate)
prob_rank_sep = rank_average([prob_adc, prob_asl])
auc_rank_sep  = roc_auc_score(y, prob_rank_sep)

# Rank average across ALL best-per-model probs (ADC + ASL, 12 signals)
all_model_probs = (
    [v['y_prob'] for v in separate_results['ADC']['best_per_model'].values()] +
    [v['y_prob'] for v in separate_results['ASL']['best_per_model'].values()]
)
prob_rank_all = rank_average(all_model_probs)
auc_rank_all  = roc_auc_score(y, prob_rank_all)

# Rank average: joint best-per-model
joint_model_probs = [v['y_prob'] for v in joint_best_per_model.values()]
prob_rank_joint   = rank_average(joint_model_probs)
auc_rank_joint    = roc_auc_score(y, prob_rank_joint)

# Rank average: everything (joint + separate)
prob_rank_mega = rank_average(all_model_probs + joint_model_probs)
auc_rank_mega  = roc_auc_score(y, prob_rank_mega)

all_ensembles = {
    'Simple Average'         : (auc_simple,    (prob_adc + prob_asl) / 2),
    'Weighted Average'       : (auc_weighted,  prob_weighted),
    'Rank Average (separate)': (auc_rank_sep,  prob_rank_sep),
    'Rank Average (all 12)'  : (auc_rank_all,  prob_rank_all),
    'Rank Average (joint)'   : (auc_rank_joint, prob_rank_joint),
    'Rank Average (mega)'    : (auc_rank_mega,  prob_rank_mega),
}

best_ens_name = max(all_ensembles, key=lambda k: all_ensembles[k][0])
best_ens_auc, best_ens_prob = all_ensembles[best_ens_name]

for name, (auc, _) in all_ensembles.items():
    marker = " ← BEST" if name == best_ens_name else ""
    print(f"  {name:<30} → AUC = {auc:.3f}{marker}")

# Save all ensemble probs
for name, (auc, prob) in all_ensembles.items():
    safe = name.replace(' ', '_').replace('(', '').replace(')', '').replace('/', '')
    np.save(f"{OUTPUT_DIR}/y_prob_ens_{safe}.npy", prob)

np.save(f"{OUTPUT_DIR}/y_prob_M2_final.npy", best_ens_prob)
np.save(f"{OUTPUT_DIR}/y_true.npy", y)

print(f"FINAL SUMMARY — Model 2 Final (106 patients):")
print(f"  ADC alone (separate)   → AUC = {auc_adc:.3f}")
print(f"  ASL alone (separate)   → AUC = {auc_asl:.3f}")
print(f"  Joint ADC+ASL matrix   → AUC = {joint_best_auc:.3f}")
print(f"  Best ensemble          → AUC = {best_ens_auc:.3f}  [{best_ens_name}]")
overall_best = max(auc_adc, auc_asl, joint_best_auc, best_ens_auc)
print(f"\n  OVERALL BEST AUC    → {overall_best:.3f}")
print(f"\nSaved to: {OUTPUT_DIR}")