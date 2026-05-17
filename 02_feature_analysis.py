import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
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
OUTPUT_DIR = r".\Code\Model 2\results_model2_features"

N_SPLITS     = 2
RANDOM_STATE = 42
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── HELPERS ─────────────────────────────────────────────────────────────────
def get_features(df, prefixes):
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

def run_with_importance(X, y, k, model, feature_names, scorer='mutual_info'):
    """
    2-fold CV. For each fold:
      - Scale, select top-k features, SMOTE, fit
      - Collect feature importances (LightGBM native or permutation)
    Returns:
      - OOF probabilities
      - importance_df: mean importance across folds for every original feature
    """
    cv          = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    y_probs     = np.zeros(len(y))
    score_fn    = mutual_info_classif if scorer == 'mutual_info' else f_classif

    # Accumulate importance per original feature across folds
    importance_accumulator = np.zeros(len(feature_names))
    fold_count             = 0

    for train_idx, test_idx in cv.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr       = y[train_idx]

        # Scale
        scaler = StandardScaler()
        X_tr   = scaler.fit_transform(X_tr)
        X_te   = scaler.transform(X_te)

        # Select top-k
        k_actual = min(k, X_tr.shape[1])
        selector = SelectKBest(score_fn, k=k_actual)
        X_tr_sel = selector.fit_transform(X_tr, y_tr)
        X_te_sel = selector.transform(X_te)

        # Which original features were selected?
        selected_mask    = selector.get_support()
        selected_indices = np.where(selected_mask)[0]

        # SMOTE
        n_loss = sum(y_tr == 1)
        if n_loss < 2:
            continue
        smote        = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(3, n_loss - 1))
        X_tr_res, y_tr_res = smote.fit_resample(X_tr_sel, y_tr)

        # Fit
        model.fit(X_tr_res, y_tr_res)
        y_probs[test_idx] = model.predict_proba(X_te_sel)[:, 1]

        # Get importance for selected features
        if hasattr(model, 'feature_importances_'):
            fold_importances = model.feature_importances_
        else:
            # Permutation importance for models without native importance (SVM etc.)
            perm = permutation_importance(model, X_te_sel, y[test_idx],
                                          n_repeats=10, random_state=RANDOM_STATE,
                                          scoring='roc_auc')
            fold_importances = np.clip(perm.importances_mean, 0, None)

        # Map back to original feature space
        for i, orig_idx in enumerate(selected_indices):
            if i < len(fold_importances):
                importance_accumulator[orig_idx] += fold_importances[i]

        fold_count += 1

    # Average importance across folds
    if fold_count > 0:
        importance_accumulator /= fold_count

    importance_df = pd.DataFrame({
        'feature'   : feature_names,
        'importance': importance_accumulator,
        'sequence'  : ['ADC' if f.startswith('ADC_') else 'ASL' for f in feature_names]
    }).sort_values('importance', ascending=False).reset_index(drop=True)
    importance_df['rank'] = importance_df.index + 1

    auc = roc_auc_score(y, y_probs)
    return y_probs, importance_df, auc

# ─── LOAD DATA ───────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
y  = df['ATRX_label'].values
print(f"Total patients: {len(df)}")
print(f"ATRX breakdown:\n{df['ATRX'].value_counts()}\n")

# ════════════════════════════════════════════════════════════════════════════
# APPROACH 1A — ADC alone (best config: RandomForest, f_classif, k=50, thr=0.97)
# ════════════════════════════════════════════════════════════════════════════
print("="*60)
print("APPROACH 1 — ADC alone (RandomForest, k=50, thr=0.97)")
print("="*60)

X_adc, adc_names = get_features(df, ['ADC'])
X_adc_clean, adc_clean_names = remove_correlated(X_adc, adc_names, threshold=0.97)

model_adc = RandomForestClassifier(
    n_estimators=500, class_weight='balanced',
    max_features='sqrt', min_samples_leaf=2, random_state=RANDOM_STATE
)
_, imp_adc, auc_adc = run_with_importance(
    X_adc_clean, y, k=50, model=model_adc,
    feature_names=adc_clean_names, scorer='f_classif'
)
print(f"  AUC (reproduced): {auc_adc:.3f}")
print(f"\n  Top 20 ADC features:")
print(imp_adc.head(20)[['rank','feature','importance']].to_string(index=False))
imp_adc.to_csv(f"{OUTPUT_DIR}/approach1_ADC_importance.csv", index=False)

# ════════════════════════════════════════════════════════════════════════════
# APPROACH 1B — ASL alone (best config: SVM, f_classif, k=50, thr=0.90)
# Using RandomForest as proxy for importance since SVM needs permutation
# (permutation on full fold is slow — RF gives comparable ranking)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("APPROACH 1 — ASL alone (SVM best, using RF for importance)")
print("="*60)

X_asl, asl_names = get_features(df, ['ASL'])
X_asl_clean, asl_clean_names = remove_correlated(X_asl, asl_names, threshold=0.90)

model_asl = RandomForestClassifier(
    n_estimators=500, class_weight='balanced',
    max_features='sqrt', min_samples_leaf=2, random_state=RANDOM_STATE
)
_, imp_asl, auc_asl = run_with_importance(
    X_asl_clean, y, k=50, model=model_asl,
    feature_names=asl_clean_names, scorer='f_classif'
)
print(f"  AUC (RF proxy): {auc_asl:.3f}")
print(f"\n  Top 20 ASL features:")
print(imp_asl.head(20)[['rank','feature','importance']].to_string(index=False))
imp_asl.to_csv(f"{OUTPUT_DIR}/approach1_ASL_importance.csv", index=False)

# ════════════════════════════════════════════════════════════════════════════
# APPROACH 2 — Joint ADC+ASL (best config: LightGBM, mutual_info, k=20, thr=0.90)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("APPROACH 2 — Joint ADC+ASL (LightGBM, mutual_info, k=20, thr=0.90)")
print("="*60)

X_joint, joint_names = get_features(df, ['ADC', 'ASL'])
X_joint_clean, joint_clean_names = remove_correlated(X_joint, joint_names, threshold=0.90)

model_joint = LGBMClassifier(
    class_weight='balanced', n_estimators=300,
    learning_rate=0.05, min_child_samples=5,
    num_leaves=15, random_state=RANDOM_STATE, verbose=-1
)
_, imp_joint, auc_joint = run_with_importance(
    X_joint_clean, y, k=20, model=model_joint,
    feature_names=joint_clean_names, scorer='mutual_info'
)
print(f"  AUC (reproduced): {auc_joint:.3f}")
print(f"\n  Top 20 Joint features:")
print(imp_joint.head(20)[['rank','feature','sequence','importance']].to_string(index=False))
imp_joint.to_csv(f"{OUTPUT_DIR}/approach2_joint_importance.csv", index=False)

# ════════════════════════════════════════════════════════════════════════════
# GEORGE'S QUESTION 1 — ADC vs ASL split in top-20 joint features
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("GEORGE Q1 — ADC vs ASL split in top-20 joint features")
print("="*60)

top20_joint = imp_joint.head(20)
adc_count   = (top20_joint['sequence'] == 'ADC').sum()
asl_count   = (top20_joint['sequence'] == 'ASL').sum()
adc_pct     = adc_count / 20 * 100
asl_pct     = asl_count / 20 * 100

print(f"  ADC features in top-20: {adc_count} ({adc_pct:.0f}%)")
print(f"  ASL features in top-20: {asl_count} ({asl_pct:.0f}%)")
print(f"\n  ADC features: {list(top20_joint[top20_joint['sequence']=='ADC']['feature'])}")
print(f"\n  ASL features: {list(top20_joint[top20_joint['sequence']=='ASL']['feature'])}")

# ════════════════════════════════════════════════════════════════════════════
# GEORGE'S QUESTION 2 — Feature stability: did top-10 ASL/ADC survive joint?
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("GEORGE Q2 — Feature stability across approaches")
print("="*60)

# Top-10 from approach 1 (separate)
top10_adc_sep = set(imp_adc.head(10)['feature'].str.replace('ADC_','').tolist())
top10_asl_sep = set(imp_asl.head(10)['feature'].str.replace('ASL_','').tolist())

# Top-20 from approach 2 (joint) — strip prefix for comparison
top20_joint_adc = set(
    top20_joint[top20_joint['sequence']=='ADC']['feature']
    .str.replace('ADC_','').tolist()
)
top20_joint_asl = set(
    top20_joint[top20_joint['sequence']=='ASL']['feature']
    .str.replace('ASL_','').tolist()
)

overlap_adc = top10_adc_sep & top20_joint_adc
overlap_asl = top10_asl_sep & top20_joint_asl

print(f"\n  ADC — top-10 (separate) vs top-20 joint:")
print(f"  Overlap: {len(overlap_adc)}/10 features survived")
print(f"  Surviving: {sorted(overlap_adc)}")
print(f"  Lost:      {sorted(top10_adc_sep - top20_joint_adc)}")

print(f"\n  ASL — top-10 (separate) vs top-20 joint:")
print(f"  Overlap: {len(overlap_asl)}/10 features survived")
print(f"  Surviving: {sorted(overlap_asl)}")
print(f"  Lost:      {sorted(top10_asl_sep - top20_joint_asl)}")

# ════════════════════════════════════════════════════════════════════════════
# RAFAEL DUMP — clean ordered feature list for biological interpretation
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("RAFAEL DUMP — paste this to ChatGPT / Rafael")
print("="*60)

print("\n--- TOP 20 JOINT FEATURES (ranked by importance) ---")
for _, row in imp_joint.head(20).iterrows():
    print(f"  {int(row['rank']):2d}. [{row['sequence']}] {row['feature']}  (importance={row['importance']:.4f})")

print("\n--- TOP 10 ADC FEATURES (separate model) ---")
for _, row in imp_adc.head(10).iterrows():
    print(f"  {int(row['rank']):2d}. {row['feature']}  (importance={row['importance']:.4f})")

print("\n--- TOP 10 ASL FEATURES (separate model) ---")
for _, row in imp_asl.head(10).iterrows():
    print(f"  {int(row['rank']):2d}. {row['feature']}  (importance={row['importance']:.4f})")

# ════════════════════════════════════════════════════════════════════════════
# BAR CHARTS — visual for paper/supplementary
# ════════════════════════════════════════════════════════════════════════════
def plot_importance(imp_df, title, filename, top_n=20, color_by_seq=False):
    data   = imp_df.head(top_n).copy()
    data   = data.sort_values('importance', ascending=True)
    colors = []
    if color_by_seq:
        colors = ['#2196F3' if s == 'ADC' else '#FF5722' for s in data['sequence']]
    else:
        colors = ['#455A64'] * len(data)

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(data['feature'], data['importance'], color=colors)
    ax.set_xlabel('Mean Feature Importance', fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if color_by_seq:
        from matplotlib.patches import Patch
        legend = [Patch(color='#2196F3', label='ADC'), Patch(color='#FF5722', label='ASL')]
        ax.legend(handles=legend, loc='lower right')

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/{filename}", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {filename} ")

print("\n")
plot_importance(imp_adc, 'Top 20 ADC Features — Approach 1 (Separate)',
                'importance_ADC_separate.png')
plot_importance(imp_asl, 'Top 20 ASL Features — Approach 1 (Separate)',
                'importance_ASL_separate.png')
plot_importance(imp_joint, 'Top 20 Joint ADC+ASL Features — Approach 2',
                'importance_joint.png', color_by_seq=True)

summary = pd.DataFrame({
    'rank_joint'    : imp_joint.head(20)['rank'].values,
    'feature_joint' : imp_joint.head(20)['feature'].values,
    'sequence'      : imp_joint.head(20)['sequence'].values,
    'importance_joint': imp_joint.head(20)['importance'].values,
})
summary.to_csv(f"{OUTPUT_DIR}/feature_summary.csv", index=False)
