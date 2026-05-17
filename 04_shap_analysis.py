import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

# ─── CONFIG ──────────────────────────────────────────────────────────────────
CSV_PATH   = r".\Code\Model 1A\radiomics_features.csv"
OUTPUT_DIR = r".\Code\Model 2\results_model2_shap"

# Best joint config confirmed:
# LightGBM, mutual_info, k=20, threshold=0.90
THRESHOLD    = 0.90
K            = 20
RANDOM_STATE = 42
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── LOAD ────────────────────────────────────────────────────────────────────
df    = pd.read_csv(CSV_PATH)
y     = df['ATRX_label'].values
cols  = [c for c in df.columns if c.startswith('ADC_') or c.startswith('ASL_')]
X_raw = df[cols].values
X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)

print(f"Total patients: {len(df)}")
print(f"ATRX breakdown: Intact={sum(y==0)}, Loss={sum(y==1)}")
print(f"Joint features before correlation removal: {len(cols)}")

# ─── CORRELATION REMOVAL ─────────────────────────────────────────────────────
df_tmp  = pd.DataFrame(X_raw, columns=cols)
corr    = df_tmp.corr().abs()
upper   = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
to_drop = [c for c in upper.columns if any(upper[c] > THRESHOLD)]
df_clean = df_tmp.drop(columns=to_drop)
X_clean  = df_clean.values
clean_names = df_clean.columns.tolist()
print(f"Features after correlation removal (thr={THRESHOLD}): {len(clean_names)}")

# ─── SCALE ───────────────────────────────────────────────────────────────────
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X_clean)

# ─── FEATURE SELECTION (top-20 via mutual info) ───────────────────────────────
selector = SelectKBest(mutual_info_classif, k=K)
X_selected = selector.fit_transform(X_scaled, y)
selected_mask  = selector.get_support()
selected_names = [clean_names[i] for i in range(len(clean_names)) if selected_mask[i]]

print(f"Top-{K} features selected by mutual information:")
for i, name in enumerate(selected_names):
    seq = 'ADC' if name.startswith('ADC_') else 'ASL'
    print(f"  {i+1:2d}. [{seq}] {name}")

# ─── SMOTE ON FULL DATASET (for training only) ────────────────────────────────
n_loss = sum(y == 1)
smote  = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(3, n_loss - 1))
X_resampled, y_resampled = smote.fit_resample(X_selected, y)
print(f"\nAfter SMOTE: {sum(y_resampled==0)} Intact, {sum(y_resampled==1)} Loss")

# ─── TRAIN LIGHTGBM ON FULL DATASET ──────────────────────────────────────────
print("\nTraining LightGBM on full dataset for SHAP...")
model = LGBMClassifier(
    class_weight='balanced', n_estimators=300,
    learning_rate=0.05, min_child_samples=5,
    num_leaves=15, random_state=RANDOM_STATE, verbose=-1
)
model.fit(X_resampled, y_resampled)
print("Training complete ")

# ─── SHAP VALUES ─────────────────────────────────────────────────────────────
print("\nComputing SHAP values...")
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_selected)

# For binary classification LightGBM, shap_values may be a list [class0, class1]
# We want class 1 (ATRX Loss)
if isinstance(shap_values, list):
    shap_vals = shap_values[1]
else:
    shap_vals = shap_values

print(f"SHAP values shape: {shap_vals.shape}")

# Clean feature names for plotting (strip prefix and 'original_')
def clean_name(name):
    name = name.replace('ADC_original_', 'ADC — ')
    name = name.replace('ASL_original_', 'ASL — ')
    return name

plot_names = [clean_name(n) for n in selected_names]

# ─── FIGURE 1: SHAP Summary Plot (Beeswarm) ──────────────────────────────────
print("\nPlotting SHAP beeswarm summary...")
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(
    shap_vals, X_selected,
    feature_names=plot_names,
    show=False, plot_type='dot',
    color_bar=True
)
plt.title('SHAP Summary — Joint ADC+ASL Model\n(ATRX Loss prediction)',
          fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/shap_beeswarm.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved shap_beeswarm.png ")

# ─── FIGURE 2: SHAP Bar Plot (mean absolute importance) ──────────────────────
print("Plotting SHAP bar plot...")
mean_abs_shap = np.abs(shap_vals).mean(axis=0)
shap_df = pd.DataFrame({
    'feature'      : selected_names,
    'feature_clean': plot_names,
    'mean_abs_shap': mean_abs_shap,
    'sequence'     : ['ADC' if n.startswith('ADC_') else 'ASL' for n in selected_names]
}).sort_values('mean_abs_shap', ascending=True)

colors = ['#1565C0' if s == 'ADC' else '#E53935' for s in shap_df['sequence']]

fig, ax = plt.subplots(figsize=(10, 8))
bars = ax.barh(shap_df['feature_clean'], shap_df['mean_abs_shap'], color=colors)
ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
ax.set_title('SHAP Feature Importance — Joint ADC+ASL Model',
             fontsize=13, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

from matplotlib.patches import Patch
legend = [Patch(color='#1565C0', label='ADC'), Patch(color='#E53935', label='ASL')]
ax.legend(handles=legend, loc='lower right', fontsize=11)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/shap_bar.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved shap_bar.png ")

# ─── FIGURE 3: SHAP Waterfall for a representative ATRX Loss patient ─────────
print("Plotting SHAP waterfall (representative Loss patient)...")
loss_indices = np.where(y == 1)[0]

# Pick the patient with highest predicted probability of Loss
y_pred_prob = model.predict_proba(X_selected)[:, 1]
loss_probs  = [(i, y_pred_prob[i]) for i in loss_indices]
best_loss_idx = max(loss_probs, key=lambda x: x[1])[0]

print(f"  Representative Loss patient index: {best_loss_idx} "
      f"(predicted prob={y_pred_prob[best_loss_idx]:.3f})")

explanation = shap.Explanation(
    values     = shap_vals[best_loss_idx],
    base_values= explainer.expected_value[1] if isinstance(explainer.expected_value, list)
                 else explainer.expected_value,
    data       = X_selected[best_loss_idx],
    feature_names = plot_names
)

fig, ax = plt.subplots(figsize=(10, 8))
shap.waterfall_plot(explanation, show=False, max_display=15)
plt.title(f'SHAP Waterfall — Representative ATRX Loss Patient\n'
          f'(predicted probability = {y_pred_prob[best_loss_idx]:.3f})',
          fontsize=12, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/shap_waterfall_loss.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved shap_waterfall_loss.png ")

# ─── SAVE SHAP SUMMARY TABLE ─────────────────────────────────────────────────
shap_summary = pd.DataFrame({
    'rank'         : range(1, len(selected_names)+1),
    'feature'      : selected_names,
    'sequence'     : ['ADC' if n.startswith('ADC_') else 'ASL' for n in selected_names],
    'mean_abs_shap': np.abs(shap_vals).mean(axis=0)[
        np.argsort(np.abs(shap_vals).mean(axis=0))[::-1]
    ]
})
# Re-sort by mean_abs_shap descending
shap_summary = shap_df[['feature','sequence','mean_abs_shap']].sort_values(
    'mean_abs_shap', ascending=False).reset_index(drop=True)
shap_summary.insert(0, 'rank', range(1, len(shap_summary)+1))
shap_summary.to_csv(f"{OUTPUT_DIR}/shap_summary.csv", index=False)
print("  Saved shap_summary.csv ")

# ─── PRINT SUMMARY ───────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("SHAP SUMMARY — Top 20 Features by Mean |SHAP Value|")
print("="*60)
for _, row in shap_summary.iterrows():
    print(f"  {int(row['rank']):2d}. [{row['sequence']}] "
          f"{row['feature']:<60} SHAP={row['mean_abs_shap']:.4f}")

adc_shap = shap_summary[shap_summary['sequence']=='ADC']['mean_abs_shap'].sum()
asl_shap = shap_summary[shap_summary['sequence']=='ASL']['mean_abs_shap'].sum()
total    = adc_shap + asl_shap
print(f"\n  ADC total SHAP contribution: {adc_shap:.4f} ({adc_shap/total*100:.1f}%)")
print(f"  ASL total SHAP contribution: {asl_shap:.4f} ({asl_shap/total*100:.1f}%)")
print(f"All SHAP outputs saved to: {OUTPUT_DIR}")
