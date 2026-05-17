import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    roc_curve, precision_recall_curve, confusion_matrix
)
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

# ─── CONFIG ──────────────────────────────────────────────────────────────────
RESULTS_DIR = r".\Code\Model 2\results_model2_final"
OUTPUT_DIR  = r".\Code\Model 2\results_model2_metrics"
N_BOOT      = 1000
RANDOM_STATE = 42
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)
rng = np.random.default_rng(RANDOM_STATE)

# ─── LOAD ────────────────────────────────────────────────────────────────────
y_true      = np.load(f"{RESULTS_DIR}/y_true.npy")
y_prob_adc  = np.load(f"{RESULTS_DIR}/y_prob_ADC.npy")
y_prob_asl  = np.load(f"{RESULTS_DIR}/y_prob_ASL.npy")
y_prob_joint = np.load(f"{RESULTS_DIR}/y_prob_joint.npy")
y_prob_ens  = np.load(f"{RESULTS_DIR}/y_prob_M2_final.npy")  # rank avg joint

MODELS = {
    'ADC alone'      : y_prob_adc,
    'ASL alone'      : y_prob_asl,
    'Joint ADC+ASL'  : y_prob_joint,
    'Ensemble (rank)': y_prob_ens,
}

# ─── HELPERS ─────────────────────────────────────────────────────────────────
def youden_threshold(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    return thresholds[np.argmax(j)]

def compute_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    sens  = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec  = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv   = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv   = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1    = 2*tp / (2*tp + fp + fn) if (2*tp + fp + fn) > 0 else 0
    bacc  = (sens + spec) / 2
    auc   = roc_auc_score(y_true, y_prob)
    prauc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    return {
        'AUC'              : auc,
        'PR_AUC'           : prauc,
        'Brier'            : brier,
        'Threshold'        : threshold,
        'Sensitivity'      : sens,
        'Specificity'      : spec,
        'PPV'              : ppv,
        'NPV'              : npv,
        'F1'               : f1,
        'Balanced_Accuracy': bacc,
    }

def bootstrap_metrics(y_true, y_prob, n_boot=1000):
    records = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt  = y_true[idx]
        yp  = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        thr = youden_threshold(yt, yp)
        m   = compute_metrics(yt, yp, thr)
        records.append(m)
    return pd.DataFrame(records)

def ci(boot_df, col, alpha=0.95):
    lo = (1 - alpha) / 2
    hi = 1 - lo
    vals = boot_df[col].dropna()
    return np.percentile(vals, lo*100), np.percentile(vals, hi*100)

# ─── MAIN METRICS LOOP ───────────────────────────────────────────────────────
print("="*60)
print("Model 2 — Full Metrics with Bootstrap CIs (n=1000)")
print("="*60)

all_rows = []

for model_name, y_prob in MODELS.items():
    print(f"\n  Computing: {model_name}...")

    thr     = youden_threshold(y_true, y_prob)
    metrics = compute_metrics(y_true, y_prob, thr)
    boot_df = bootstrap_metrics(y_true, y_prob, N_BOOT)

    row = {'Model': model_name}
    for metric, val in metrics.items():
        lo, hi = ci(boot_df, metric)
        if metric == 'Threshold':
            row[metric] = f"{val:.3f}"
        elif metric == 'Brier':
            row[metric] = f"{val:.3f} ({lo:.3f}–{hi:.3f})"
        else:
            row[metric] = f"{val:.3f} ({lo:.3f}–{hi:.3f})"

    all_rows.append(row)

    print(f"    AUC:               {metrics['AUC']:.3f}")
    print(f"    PR-AUC:            {metrics['PR_AUC']:.3f}")
    print(f"    Brier Score:       {metrics['Brier']:.3f}")
    print(f"    Threshold:         {metrics['Threshold']:.3f}")
    print(f"    Sensitivity:       {metrics['Sensitivity']:.3f}")
    print(f"    Specificity:       {metrics['Specificity']:.3f}")
    print(f"    PPV:               {metrics['PPV']:.3f}")
    print(f"    NPV:               {metrics['NPV']:.3f}")
    print(f"    F1:                {metrics['F1']:.3f}")
    print(f"    Balanced Accuracy: {metrics['Balanced_Accuracy']:.3f}")

# ─── SAVE METRICS TABLE ──────────────────────────────────────────────────────
metrics_df = pd.DataFrame(all_rows)
metrics_df.to_csv(f"{OUTPUT_DIR}/model2_full_metrics.csv", index=False)
print(f"\n  Saved model2_full_metrics.csv ")

# ─── DELONG TEST ─────────────────────────────────────────────────────────────
def delong_test(y_true, y_prob1, y_prob2):
    """DeLong test for comparing two AUCs."""
    def auc_and_var(y_true, y_prob):
        n1 = sum(y_true == 1)
        n0 = sum(y_true == 0)
        pos = y_prob[y_true == 1]
        neg = y_prob[y_true == 0]
        V10 = np.array([np.mean(p > neg) + 0.5 * np.mean(p == neg) for p in pos])
        V01 = np.array([np.mean(n < pos) + 0.5 * np.mean(n == pos) for n in neg])
        auc = np.mean(V10)
        var = (np.var(V10, ddof=1) / n1) + (np.var(V01, ddof=1) / n0)
        return auc, var, V10, V01

    auc1, var1, V10_1, V01_1 = auc_and_var(y_true, y_prob1)
    auc2, var2, V10_2, V01_2 = auc_and_var(y_true, y_prob2)

    n1 = sum(y_true == 1)
    n0 = sum(y_true == 0)
    cov = (np.cov(V10_1, V10_2, ddof=1)[0,1] / n1 +
           np.cov(V01_1, V01_2, ddof=1)[0,1] / n0)

    se   = np.sqrt(var1 + var2 - 2 * cov)
    if se == 0:
        return auc1, auc2, np.nan, np.nan
    z    = (auc1 - auc2) / se
    pval = 2 * (1 - stats.norm.cdf(abs(z)))
    return auc1, auc2, z, pval

print("\n" + "="*60)
print("DeLong Tests")
print("="*60)

comparisons = [
    ('ADC alone',     'ASL alone',       y_prob_adc,   y_prob_asl),
    ('ADC alone',     'Joint ADC+ASL',   y_prob_adc,   y_prob_joint),
    ('ASL alone',     'Joint ADC+ASL',   y_prob_asl,   y_prob_joint),
    ('Joint ADC+ASL', 'Ensemble (rank)', y_prob_joint, y_prob_ens),
]

delong_rows = []
for name1, name2, p1, p2 in comparisons:
    auc1, auc2, z, pval = delong_test(y_true, p1, p2)
    sig = "✅ significant" if pval < 0.05 else "ns"
    print(f"\n  {name1} vs {name2}:")
    print(f"    AUC1={auc1:.3f}  AUC2={auc2:.3f}  z={z:.3f}  p={pval:.6f}  {sig}")
    delong_rows.append({
        'Comparison'  : f"{name1} vs {name2}",
        'AUC1'        : round(auc1, 3),
        'AUC2'        : round(auc2, 3),
        'Z'           : round(z, 3),
        'P_value'     : round(pval, 6),
        'Significant' : 'Yes' if pval < 0.05 else 'No'
    })

delong_df = pd.DataFrame(delong_rows)
delong_df.to_csv(f"{OUTPUT_DIR}/model2_delong.csv", index=False)
print(f"\n  Saved model2_delong.csv ")

# ─── ROC CURVE ───────────────────────────────────────────────────────────────
print("\n  Plotting ROC curve...")
colors = ['#90A4AE', '#42A5F5', '#1565C0', '#E53935']
fig, ax = plt.subplots(figsize=(7, 6))

for (model_name, y_prob), color in zip(MODELS.items(), colors):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    lw  = 2.5 if model_name == 'Joint ADC+ASL' else 1.5
    ls  = '-' if model_name != 'Ensemble (rank)' else '--'
    ax.plot(fpr, tpr, color=color, lw=lw, ls=ls,
            label=f"{model_name} (AUC={auc:.3f})")

ax.plot([0,1],[0,1],'k--', lw=1, alpha=0.5)
ax.set_xlabel('1 − Specificity', fontsize=12)
ax.set_ylabel('Sensitivity', fontsize=12)
ax.set_title('ROC Curves — Model 2 (ADC + ASL)', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/model2_ROC.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved model2_ROC.png ")

# ─── PR CURVE ────────────────────────────────────────────────────────────────
print("  Plotting PR curve...")
fig, ax = plt.subplots(figsize=(7, 6))
baseline = y_true.mean()

for (model_name, y_prob), color in zip(MODELS.items(), colors):
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    prauc = average_precision_score(y_true, y_prob)
    lw  = 2.5 if model_name == 'Joint ADC+ASL' else 1.5
    ls  = '-' if model_name != 'Ensemble (rank)' else '--'
    ax.plot(rec, prec, color=color, lw=lw, ls=ls,
            label=f"{model_name} (PR-AUC={prauc:.3f})")

ax.axhline(baseline, color='k', ls='--', lw=1, alpha=0.5,
           label=f"Baseline (prevalence={baseline:.2f})")
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('PR Curves — Model 2 (ADC + ASL)', fontsize=13, fontweight='bold')
ax.legend(loc='upper right', fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/model2_PR.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved model2_PR.png ")

# ─── CALIBRATION PLOT ────────────────────────────────────────────────────────
print("  Plotting calibration curves...")
from sklearn.calibration import calibration_curve

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0,1],[0,1],'k--', lw=1, alpha=0.5, label='Perfect calibration')

for (model_name, y_prob), color in zip(MODELS.items(), colors):
    try:
        fraction_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=8)
        lw = 2.5 if model_name == 'Joint ADC+ASL' else 1.5
        ls = '-' if model_name != 'Ensemble (rank)' else '--'
        ax.plot(mean_pred, fraction_pos, color=color, lw=lw, ls=ls,
                marker='o', markersize=5, label=model_name)
    except Exception as e:
        print(f"    Calibration error for {model_name}: {e}")

ax.set_xlabel('Mean Predicted Probability', fontsize=12)
ax.set_ylabel('Fraction of Positives', fontsize=12)
ax.set_title('Calibration Curves — Model 2 (ADC + ASL)', fontsize=13, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/model2_calibration.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved model2_calibration.png ✅")

# ─── DECISION CURVE ANALYSIS ─────────────────────────────────────────────────
print("  Plotting DCA...")
thresholds = np.linspace(0.01, 0.5, 100)
prevalence = y_true.mean()

def net_benefit(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    n  = len(y_true)
    nb = (tp / n) - (fp / n) * (threshold / (1 - threshold))
    return nb

fig, ax = plt.subplots(figsize=(8, 6))

# Treat all
nb_all = [prevalence - (1 - prevalence) * (t / (1 - t)) for t in thresholds]
ax.plot(thresholds, nb_all, 'k-', lw=1.5, alpha=0.6, label='Treat all')
ax.axhline(0, color='k', ls='--', lw=1, alpha=0.4, label='Treat none')

for (model_name, y_prob), color in zip(MODELS.items(), colors):
    nb_vals = [net_benefit(y_true, y_prob, t) for t in thresholds]
    lw = 2.5 if model_name == 'Joint ADC+ASL' else 1.5
    ls = '-' if model_name != 'Ensemble (rank)' else '--'
    ax.plot(thresholds, nb_vals, color=color, lw=lw, ls=ls, label=model_name)

ax.set_xlim(0, 0.5)
ax.set_ylim(-0.05, prevalence + 0.05)
ax.set_xlabel('Threshold Probability', fontsize=12)
ax.set_ylabel('Net Benefit', fontsize=12)
ax.set_title('Decision Curve Analysis — Model 2 (ADC + ASL)', fontsize=13, fontweight='bold')
ax.legend(loc='upper right', fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/model2_DCA.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved model2_DCA.png ✅")

# ─── FINAL SUMMARY ───────────────────────────────────────────────────────────
print("FINAL METRICS SUMMARY ")
print(metrics_df.to_string(index=False))
print(f"All outputs saved to: {OUTPUT_DIR}")
