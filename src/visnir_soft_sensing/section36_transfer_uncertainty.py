"""Generated from the supplied multisystem Vis-NIR analysis notebook.

This module is intended to support the English, GitHub-ready notebooks.
"""
from visnir_soft_sensing.section35_validation import *  # noqa: F401,F403

# ============================================================
# 3.6.1 Leave-one-system-out cross-system transfer validation
# ============================================================
loso_summaries, loso_metrics, loso_predictions = [], [], []
# Disable stacking by default in LOSO to avoid target-system information leakage.
loso_cfg = replace(full_cfg, use_stacking=False, n_ensemble=1 if FAST_RUN else full_cfg.n_ensemble)

for held_system in SYSTEMS:
    test_idx_loso = np.where(meta['System'].values == held_system)[0]
    train_pool_loso = np.where(meta['System'].values != held_system)[0]
    # Create an internal validation set from source systems only.
    labels_loso = make_strat_labels(meta.iloc[train_pool_loso].reset_index(drop=True), Y_raw[train_pool_loso], M_raw[train_pool_loso])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tr_local, va_local = next(sss.split(np.zeros(len(train_pool_loso)), labels_loso))
    cal_loso = train_pool_loso[tr_local]
    val_loso = train_pool_loso[va_local]
    print('\n' + '='*80)
    print(f'LOSO held-out system: {held_system}; train={len(cal_loso)}, val={len(val_loso)}, test={len(test_idx_loso)}')
    res = run_transformer_experiment(cal_loso, val_loso, test_idx_loso, loso_cfg, experiment_name=f'LOSO_{held_system}', seed=SEED+20, loso_unknown_test=True)
    res['summary']['HeldOutSystem'] = held_system
    res['metrics']['HeldOutSystem'] = held_system
    res['predictions']['HeldOutSystem'] = held_system
    loso_summaries.append(res['summary'])
    loso_metrics.append(res['metrics'])
    loso_predictions.append(res['predictions'])

loso_summary_df = pd.concat(loso_summaries, ignore_index=True)
loso_metric_df = pd.concat(loso_metrics, ignore_index=True)
loso_pred_df = pd.concat(loso_predictions, ignore_index=True)
display(loso_summary_df)
display(loso_metric_df)
loso_summary_df.to_csv(TABLE_DIR / '3_6_loso_summary.csv', index=False, encoding='utf-8-sig')
loso_metric_df.to_csv(TABLE_DIR / '3_6_loso_metrics_by_target.csv', index=False, encoding='utf-8-sig')
loso_pred_df.to_csv(TABLE_DIR / '3_6_loso_predictions.csv', index=False, encoding='utf-8-sig')

# Figure 3.6A: LOSO performance by held-out system.
plt.figure(figsize=(7.2, 4.8))
x = np.arange(len(loso_summary_df))
plt.bar(x - 0.2, loso_summary_df['Common_R2'], width=0.4, label='Common R²')
plt.bar(x + 0.2, loso_summary_df['Specific_R2'], width=0.4, label='Specific R²')
plt.xticks(x, loso_summary_df['HeldOutSystem'])
plt.ylabel('LOSO R²')
plt.xlabel('Held-out system')
plt.title('Leave-one-system-out transferability')
plt.legend(frameon=False)
savefig('Fig3_6A_loso_common_specific_R2.png')

# Figure 3.6B: LOSO target-level heatmap.
loso_heat = loso_metric_df.pivot_table(index='Parameter', columns='HeldOutSystem', values='R2').reindex(TARGET_NAMES)
plt.figure(figsize=(7.8, 6.2))
im = plt.imshow(loso_heat.values, aspect='auto', vmin=-0.5, vmax=1.0, cmap='coolwarm')
plt.colorbar(im, label='R²')
plt.xticks(range(len(loso_heat.columns)), loso_heat.columns)
plt.yticks(range(len(loso_heat.index)), loso_heat.index)
plt.title('LOSO target-wise R² heatmap')
for i in range(loso_heat.shape[0]):
    for j in range(loso_heat.shape[1]):
        v = loso_heat.values[i, j]
        if np.isfinite(v):
            plt.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7)
savefig('Fig3_6B_loso_target_heatmap.png')

## 3.6.1b LOSO few-shot calibration for common parameters

# ============================================================
# 3.6.1b LOSO + few-shot target-system calibration for common parameters
# ============================================================
# Objective: train on any three systems and predict common parameters in the fourth system;
# then add 10, 20, ..., 80 labeled target-system calibration samples
# to quantify whether cross-system prediction improves.

from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge

COMMON_FEWSHOT_SIZES = [0, 10, 20, 30, 40, 50, 60, 70, 80]
COMMON_FEWSHOT_REPEATS = 5 if FAST_RUN else 10
COMMON_FEWSHOT_MODELS = ['PLS', 'RF', 'ExtraTrees', 'Ridge']
COMMON_FEWSHOT_RANDOM_STATE = SEED + 360

# Keep False for a rapid benchmark; set True to run the enhanced Transformer.
RUN_COMMON_FEWSHOT_TRANSFORMER = True


def make_common_fewshot_model(model_name: str, n_train: int, n_features: int):
    """Build a single-target regressor for few-shot LOSO analysis."""
    model_name = model_name.lower()
    if model_name == 'pls':
        n_comp = min(20, max(2, n_train // 5), n_features, max(2, n_train - 1))
        return make_pipeline(StandardScaler(), PLSRegression(n_components=n_comp))
    if model_name == 'rf':
        return make_pipeline(
            StandardScaler(),
            RandomForestRegressor(
                n_estimators=200 if FAST_RUN else 500,
                max_features='sqrt',
                min_samples_leaf=2,
                random_state=COMMON_FEWSHOT_RANDOM_STATE,
                n_jobs=-1
            )
        )
    if model_name == 'extratrees':
        return make_pipeline(
            StandardScaler(),
            ExtraTreesRegressor(
                n_estimators=200 if FAST_RUN else 500,
                max_features='sqrt',
                min_samples_leaf=2,
                random_state=COMMON_FEWSHOT_RANDOM_STATE,
                n_jobs=-1
            )
        )
    if model_name == 'ridge':
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    raise ValueError(f'Unknown model_name: {model_name}')


def common_target_valid_rows(indices):
    """Select rows with at least one available common-parameter label."""
    common_j = [TARGET_NAMES.index(t) for t in COMMON_TARGETS]
    indices = np.asarray(indices)
    return indices[(M_raw[indices][:, common_j] > 0).any(axis=1)]


def fit_predict_common_single_target(train_idx, test_idx, target_name, model_name, preprocess_method=BEST_PREPROCESS):
    """Fit one common-parameter model using training-only preprocessing and standardization."""
    j = TARGET_NAMES.index(target_name)
    train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)
    train_valid = train_idx[M_raw[train_idx, j] > 0]
    test_valid = test_idx[M_raw[test_idx, j] > 0]

    if len(train_valid) < 8 or len(test_valid) < 3:
        return None

    ref = X_raw[train_valid].mean(axis=0)
    Xtr = preprocess_all(X_raw[train_valid], preprocess_method, reference=ref)
    Xte = preprocess_all(X_raw[test_valid], preprocess_method, reference=ref)
    ytr = Y_raw[train_valid, j]
    yte = Y_raw[test_valid, j]

    model = make_common_fewshot_model(model_name, len(train_valid), Xtr.shape[1])
    model.fit(Xtr, ytr)
    pred = np.asarray(model.predict(Xte)).reshape(-1)

    return {
        'Parameter': target_name,
        'Measured': yte,
        'Predicted': pred,
        'n_train_valid': len(train_valid),
        'n_test_valid': len(test_valid)
    }


def run_loso_common_fewshot_sklearn(
    fewshot_sizes=COMMON_FEWSHOT_SIZES,
    repeats=COMMON_FEWSHOT_REPEATS,
    model_names=COMMON_FEWSHOT_MODELS,
    preprocess_method=BEST_PREPROCESS,
    seed=COMMON_FEWSHOT_RANDOM_STATE
):
    """Train on three systems and add target-system few-shot calibration to evaluate common-parameter transfer."""
    metric_rows = []
    pred_rows = []

    common_j = [TARGET_NAMES.index(t) for t in COMMON_TARGETS]

    for held_system in SYSTEMS:
        source_all = np.where(meta['System'].values != held_system)[0]
        target_all = np.where(meta['System'].values == held_system)[0]
        target_labeled = common_target_valid_rows(target_all)

        if len(target_labeled) < 5:
            print(f'[Skip] {held_system}: target system has insufficient common-parameter labels.')
            continue

        for k in fewshot_sizes:
            if k >= len(target_labeled):
                print(f'[Skip] {held_system}, k={k}: no test samples left.')
                continue

            for rep in range(repeats):
                rng = np.random.default_rng(seed + rep * 1000 + k * 37 + SYSTEM_TO_ID[held_system] * 101)
                few_idx = np.array([], dtype=int) if k == 0 else rng.choice(target_labeled, size=k, replace=False)
                test_idx = np.setdiff1d(target_labeled, few_idx)
                train_idx = np.concatenate([source_all, few_idx])

                for model_name in model_names:
                    for target_name in COMMON_TARGETS:
                        out = fit_predict_common_single_target(
                            train_idx=train_idx,
                            test_idx=test_idx,
                            target_name=target_name,
                            model_name=model_name,
                            preprocess_method=preprocess_method
                        )
                        if out is None:
                            continue
                        yte, pred = out['Measured'], out['Predicted']
                        metric_rows.append({
                            'Analysis': 'LOSO_common_fewshot_sklearn',
                            'Model': model_name,
                            'HeldOutSystem': held_system,
                            'FewShotN': k,
                            'Repeat': rep,
                            'Parameter': target_name,
                            'R2': safe_r2(yte, pred),
                            'RMSE': safe_rmse(yte, pred),
                            'MAE': safe_mae(yte, pred),
                            'NRMSE': safe_rmse(yte, pred) / (np.nanmax(yte) - np.nanmin(yte) + 1e-12),
                            'n_source_all': int(len(source_all)),
                            'n_fewshot_target': int(len(few_idx)),
                            'n_train_total': int(len(train_idx)),
                            'n_train_valid_for_parameter': int(out['n_train_valid']),
                            'n_test_valid_for_parameter': int(out['n_test_valid'])
                        })
                        for m, p in zip(yte, pred):
                            pred_rows.append({
                                'Analysis': 'LOSO_common_fewshot_sklearn',
                                'Model': model_name,
                                'HeldOutSystem': held_system,
                                'FewShotN': k,
                                'Repeat': rep,
                                'Parameter': target_name,
                                'Measured': float(m),
                                'Predicted': float(p),
                                'Residual': float(p - m)
                            })

    metric_df = pd.DataFrame(metric_rows)
    pred_df = pd.DataFrame(pred_rows)
    return metric_df, pred_df


def summarize_common_fewshot_metrics(metric_df):
    """Summarize few-shot LOSO results with means, standard deviations, and delta R2 relative to k=0."""
    if metric_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    summary = (
        metric_df
        .groupby(['Model', 'HeldOutSystem', 'FewShotN', 'Parameter'], as_index=False)
        .agg(
            R2_mean=('R2', 'mean'), R2_std=('R2', 'std'),
            RMSE_mean=('RMSE', 'mean'), RMSE_std=('RMSE', 'std'),
            MAE_mean=('MAE', 'mean'), MAE_std=('MAE', 'std'),
            NRMSE_mean=('NRMSE', 'mean'), n_repeats=('R2', 'count')
        )
    )

    base = summary[summary['FewShotN'] == 0][['Model', 'HeldOutSystem', 'Parameter', 'R2_mean']]
    base = base.rename(columns={'R2_mean': 'R2_zero_shot'})
    delta = summary.merge(base, on=['Model', 'HeldOutSystem', 'Parameter'], how='left')
    delta['Delta_R2_vs_zero_shot'] = delta['R2_mean'] - delta['R2_zero_shot']

    return summary, delta


def plot_common_fewshot_curves(summary_df, model='PLS'):
    """Plot R2 learning curves for each common parameter as target-system sample size increases."""
    if summary_df.empty:
        return
    dfp = summary_df[summary_df['Model'] == model].copy()
    for target_name in COMMON_TARGETS:
        sub_t = dfp[dfp['Parameter'] == target_name]
        if sub_t.empty:
            continue
        plt.figure(figsize=(7.2, 4.8))
        for held_system in SYSTEMS:
            sub = sub_t[sub_t['HeldOutSystem'] == held_system].sort_values('FewShotN')
            if sub.empty:
                continue
            plt.errorbar(
                sub['FewShotN'], sub['R2_mean'], yerr=sub['R2_std'],
                marker='o', capsize=3, linewidth=1.6, label=held_system
            )
        plt.axhline(0, linestyle='--', linewidth=1, color='gray')
        plt.xlabel('Number of target-system calibration samples')
        plt.ylabel('R²')
        plt.title(f'LOSO few-shot transfer for {target_name} ({model})')
        plt.legend(frameon=False, ncol=2)
        savefig(f'Fig3_6B_fewshot_R2_curve_{model}_{target_name}.png')


def plot_common_fewshot_heatmap(summary_df, model='PLS'):
    """Plot a held-out-system by few-shot-size heatmap of mean common-parameter R2."""
    if summary_df.empty:
        return
    dfp = summary_df[summary_df['Model'] == model].copy()
    heat = dfp.groupby(['HeldOutSystem', 'FewShotN'])['R2_mean'].mean().unstack('FewShotN').reindex(SYSTEMS)
    plt.figure(figsize=(8.2, 4.2))
    im = plt.imshow(heat.values, aspect='auto', vmin=-0.5, vmax=1.0, cmap='coolwarm')
    plt.colorbar(im, label='Mean R² of common parameters')
    plt.xticks(range(heat.shape[1]), heat.columns)
    plt.yticks(range(heat.shape[0]), heat.index)
    plt.xlabel('Number of target-system calibration samples')
    plt.ylabel('Held-out system')
    plt.title(f'Few-shot calibration improves LOSO transferability ({model})')
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            v = heat.values[i, j]
            if np.isfinite(v):
                plt.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8)
    savefig(f'Fig3_6C_fewshot_heatmap_{model}.png')
    return heat


def plot_delta_r2_bar(delta_df, model='PLS', k_final=80):
    """Plot delta R2 at k_final relative to k=0 to quantify few-shot calibration gains."""
    if delta_df.empty:
        return
    dfp = delta_df[(delta_df['Model'] == model) & (delta_df['FewShotN'] == k_final)].copy()
    if dfp.empty:
        return
    pivot = dfp.pivot_table(index='Parameter', columns='HeldOutSystem', values='Delta_R2_vs_zero_shot').reindex(COMMON_TARGETS)
    plt.figure(figsize=(8.2, 4.8))
    x = np.arange(len(pivot.index))
    width = 0.18
    for n, held_system in enumerate(pivot.columns):
        plt.bar(x + (n - 1.5) * width, pivot[held_system].values, width=width, label=held_system)
    plt.axhline(0, linestyle='--', linewidth=1, color='gray')
    plt.xticks(x, pivot.index, rotation=30, ha='right')
    plt.ylabel(f'ΔR², k={k_final} vs k=0')
    plt.title(f'Few-shot calibration gain by common parameter ({model})')
    plt.legend(frameon=False, ncol=2)
    savefig(f'Fig3_6D_delta_R2_k{k_final}_{model}.png')

# ============================================================
# Safe metric functions
# Define these safe metrics before run_loso_common_fewshot_sklearn().
# ============================================================

import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def safe_r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) < 2:
        return np.nan
    
    if np.nanstd(y_true) < 1e-12:
        return np.nan
    
    return r2_score(y_true, y_pred)


def safe_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return np.nan
    
    return np.sqrt(mean_squared_error(y_true, y_pred))


def safe_mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return np.nan
    
    return mean_absolute_error(y_true, y_pred)

# ============================================================
# Run LOSO plus few-shot transfer analysis for common parameters
# ============================================================
loso_common_fewshot_metric_df, loso_common_fewshot_pred_df = run_loso_common_fewshot_sklearn(
    fewshot_sizes=COMMON_FEWSHOT_SIZES,
    repeats=COMMON_FEWSHOT_REPEATS,
    model_names=COMMON_FEWSHOT_MODELS,
    preprocess_method=BEST_PREPROCESS,
    seed=COMMON_FEWSHOT_RANDOM_STATE
)

loso_common_fewshot_summary_df, loso_common_fewshot_delta_df = summarize_common_fewshot_metrics(
    loso_common_fewshot_metric_df
)

display(loso_common_fewshot_metric_df.head())
display(loso_common_fewshot_summary_df.head())
display(loso_common_fewshot_delta_df.head())

loso_common_fewshot_metric_df.to_csv(TABLE_DIR / '3_6_loso_common_fewshot_metrics_raw.csv', index=False, encoding='utf-8-sig')
loso_common_fewshot_pred_df.to_csv(TABLE_DIR / '3_6_loso_common_fewshot_predictions.csv', index=False, encoding='utf-8-sig')
loso_common_fewshot_summary_df.to_csv(TABLE_DIR / '3_6_loso_common_fewshot_summary.csv', index=False, encoding='utf-8-sig')
loso_common_fewshot_delta_df.to_csv(TABLE_DIR / '3_6_loso_common_fewshot_delta_R2.csv', index=False, encoding='utf-8-sig')

# For the manuscript, report PLS or RF; ExtraTrees can be shown as a supplementary benchmark.
for model_name in ['PLS', 'RF']:
    plot_common_fewshot_heatmap(loso_common_fewshot_summary_df, model=model_name)
    plot_delta_r2_bar(loso_common_fewshot_delta_df, model=model_name, k_final=80)
    for target_name in COMMON_TARGETS:
        plot_common_fewshot_curves(loso_common_fewshot_summary_df, model=model_name)
        break  # The previous function already iterates over all COMMON_TARGETS

print('Saved LOSO few-shot common-parameter tables to:', TABLE_DIR)
print('Saved LOSO few-shot common-parameter figures to:', FIGURE_DIR)

# ============================================================
# Optional: run the enhanced Transformer for LOSO plus few-shot transfer
# ============================================================
# This analysis is substantially more computationally demanding than PLS, RF, or ExtraTrees.
# Run the lightweight benchmarks first, then enable RUN_COMMON_FEWSHOT_TRANSFORMER.


def run_loso_common_fewshot_transformer(
    fewshot_sizes=COMMON_FEWSHOT_SIZES,
    repeats=3 if not FAST_RUN else 1,
    seed=SEED + 460
):
    metric_rows = []
    summary_rows = []

    # Disable stacking to isolate representation transfer without target-validation leakage.
    cfg_fs = replace(
        full_cfg,
        use_stacking=False,
        n_ensemble=1 if FAST_RUN else min(3, full_cfg.n_ensemble),
        use_wgan=False  # False isolates the contribution of real target-system few-shot calibration; set True when required.
    )

    for held_system in SYSTEMS:
        source_all = np.where(meta['System'].values != held_system)[0]
        target_all = np.where(meta['System'].values == held_system)[0]
        target_labeled = common_target_valid_rows(target_all)

        if len(target_labeled) < 5:
            continue

        for k in fewshot_sizes:
            if k >= len(target_labeled):
                continue
            for rep in range(repeats):
                rng = np.random.default_rng(seed + rep * 1000 + k * 37 + SYSTEM_TO_ID[held_system] * 101)
                few_idx = np.array([], dtype=int) if k == 0 else rng.choice(target_labeled, size=k, replace=False)
                test_idx = np.setdiff1d(target_labeled, few_idx)

                # Draw validation samples only from source systems; few-shot target samples enter training only.
                labels_source = make_strat_labels(
                    meta.iloc[source_all].reset_index(drop=True),
                    Y_raw[source_all],
                    M_raw[source_all]
                )
                try:
                    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + rep)
                    tr_local, va_local = next(sss.split(np.zeros(len(source_all)), labels_source))
                except Exception:
                    tr_local, va_local = train_test_split(
                        np.arange(len(source_all)), test_size=0.20, random_state=seed + rep
                    )
                cal_idx_fs = np.concatenate([source_all[tr_local], few_idx])
                val_idx_fs = source_all[va_local]

                # At k=0, map the unseen target system to UNKNOWN; at k>0, use the calibrated target-system embedding.
                loso_unknown = (k == 0)
                exp_name = f'LOSO_fewshot_TF_{held_system}_k{k}_rep{rep}'
                print('\n' + '=' * 80)
                print(exp_name, 'train=', len(cal_idx_fs), 'val=', len(val_idx_fs), 'test=', len(test_idx))
                res = run_transformer_experiment(
                    cal_idx_fs, val_idx_fs, test_idx,
                    cfg_fs,
                    experiment_name=exp_name,
                    seed=seed + rep,
                    loso_unknown_test=loso_unknown
                )

                met = res['metrics'].copy()
                met = met[met['Parameter'].isin(COMMON_TARGETS)].copy()
                met['HeldOutSystem'] = held_system
                met['FewShotN'] = k
                met['Repeat'] = rep
                met['Model'] = 'ImprovedTransformer_noStacking'
                metric_rows.append(met)

                summary_rows.append({
                    'Model': 'ImprovedTransformer_noStacking',
                    'HeldOutSystem': held_system,
                    'FewShotN': k,
                    'Repeat': rep,
                    'Common_R2': float(met['R2'].mean()),
                    'Common_RMSE': float(met['RMSE'].mean()),
                    'Common_MAE': float(met['MAE'].mean()),
                    'n_fewshot_target': int(len(few_idx)),
                    'n_test': int(len(test_idx))
                })

    metric_df = pd.concat(metric_rows, ignore_index=True) if metric_rows else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows)
    return metric_df, summary_df


if RUN_COMMON_FEWSHOT_TRANSFORMER:
    loso_common_fewshot_tf_metric_df, loso_common_fewshot_tf_summary_df = run_loso_common_fewshot_transformer()
    loso_common_fewshot_tf_metric_df.to_csv(TABLE_DIR / '3_6_loso_common_fewshot_transformer_metrics.csv', index=False, encoding='utf-8-sig')
    loso_common_fewshot_tf_summary_df.to_csv(TABLE_DIR / '3_6_loso_common_fewshot_transformer_summary.csv', index=False, encoding='utf-8-sig')
    display(loso_common_fewshot_tf_summary_df.head())

# ============================================================
# 3.6.2 Ensemble uncertainty, 95% prediction intervals, coverage, and calibration
# ============================================================
def uncertainty_summary(pred_df):
    rows = []
    for target, g in pred_df.groupby('Parameter'):
        if len(g) < 3:
            continue
        abs_err = np.abs(g['Predicted'].values - g['Measured'].values)
        std = g['EnsembleStd'].values
        corr = np.corrcoef(abs_err, std)[0, 1] if np.std(abs_err) > 0 and np.std(std) > 0 else np.nan
        rows.append({
            'Parameter': target,
            'n': int(len(g)),
            'MAE': float(np.mean(abs_err)),
            'MeanEnsembleStd': float(np.mean(std)),
            'MeanEnsembleVariance': float(np.mean(g['EnsembleVariance'].values)),
            'ErrorUncertaintyCorrelation': float(corr) if np.isfinite(corr) else np.nan
        })
    return pd.DataFrame(rows)


def interval_coverage(pred_df, levels=(0.50, 0.68, 0.80, 0.90, 0.95), scale=1.0, eps=1e-8):
    rows = []
    for target, g in pred_df.groupby('Parameter'):
        err = g['Predicted'].values - g['Measured'].values
        sig = np.maximum(g['EnsembleStd'].values * scale, eps)
        for lev in levels:
            z = norm.ppf((1 + lev) / 2)
            covered = np.abs(err) <= z * sig
            rows.append({
                'Parameter': target,
                'NominalCoverage': lev,
                'EmpiricalCoverage': float(np.mean(covered)),
                'MeanIntervalWidth': float(np.mean(2 * z * sig)),
                'CalibrationScale': scale,
                'n': int(len(g))
            })
    return pd.DataFrame(rows)

# Quantify uncertainty using complete-model predictions on the 20% holdout set.
uq_pred = holdout_full['predictions'].copy()
# When stacking does not retain ensemble variance, use variance across Transformer members.
uq_summary_df = uncertainty_summary(uq_pred)
scale_raw = 1.0
# Estimate a conservative global scale factor for interval calibration.
err = np.abs(uq_pred['Predicted'].values - uq_pred['Measured'].values)
sig = np.maximum(uq_pred['EnsembleStd'].values, 1e-8)
calib_scale = max(1.0, float(np.quantile(err / sig, 0.95) / norm.ppf(0.975)))
coverage_uncal = interval_coverage(uq_pred, scale=scale_raw)
coverage_cal = interval_coverage(uq_pred, scale=calib_scale)

display(uq_summary_df)
display(coverage_cal.head())
uq_summary_df.to_csv(TABLE_DIR / '3_6_uncertainty_summary.csv', index=False, encoding='utf-8-sig')
coverage_uncal.to_csv(TABLE_DIR / '3_6_prediction_interval_coverage_uncalibrated.csv', index=False, encoding='utf-8-sig')
coverage_cal.to_csv(TABLE_DIR / '3_6_prediction_interval_coverage_calibrated.csv', index=False, encoding='utf-8-sig')

# Figure 3.6C: absolute error versus predictive uncertainty.
plt.figure(figsize=(7.0, 5.0))
for t in uq_pred['Parameter'].unique():
    sub = uq_pred[uq_pred['Parameter'] == t]
    plt.scatter(sub['EnsembleStd'], np.abs(sub['Predicted'] - sub['Measured']), s=24, alpha=0.65, label=t)
plt.xlabel('Ensemble prediction std')
plt.ylabel('Absolute error')
plt.title('Relationship between ensemble uncertainty and prediction error')
plt.legend(frameon=False, fontsize=7, ncol=2)
savefig('Fig3_6C_uncertainty_vs_error.png')

# Figure 3.6D: nominal-versus-empirical coverage calibration.
plt.figure(figsize=(5.6, 5.2))
mean_uncal = coverage_uncal.groupby('NominalCoverage')['EmpiricalCoverage'].mean().reset_index()
mean_cal = coverage_cal.groupby('NominalCoverage')['EmpiricalCoverage'].mean().reset_index()
plt.plot([0,1], [0,1], '--', linewidth=1, label='Ideal')
plt.plot(mean_uncal['NominalCoverage'], mean_uncal['EmpiricalCoverage'], marker='o', label='Uncalibrated')
plt.plot(mean_cal['NominalCoverage'], mean_cal['EmpiricalCoverage'], marker='s', label=f'Calibrated, scale={calib_scale:.2f}')
plt.xlabel('Nominal coverage')
plt.ylabel('Empirical coverage')
plt.title('Prediction interval calibration curve')
plt.legend(frameon=False)
savefig('Fig3_6D_prediction_interval_calibration_curve.png')

# Figure 3.6E: representative 95% prediction intervals.
plot_targets = uq_pred['Parameter'].value_counts().index[:4]
plt.figure(figsize=(9.0, 2.6 * len(plot_targets)))
for k, t in enumerate(plot_targets, 1):
    sub = uq_pred[uq_pred['Parameter'] == t].copy().reset_index(drop=True)
    z = norm.ppf(0.975)
    lower = sub['Predicted'] - z * calib_scale * sub['EnsembleStd']
    upper = sub['Predicted'] + z * calib_scale * sub['EnsembleStd']
    ax = plt.subplot(len(plot_targets), 1, k)
    x = np.arange(len(sub))
    ax.plot(x, sub['Measured'], marker='o', linestyle='', label='Measured')
    ax.plot(x, sub['Predicted'], marker='s', linestyle='-', label='Predicted')
    ax.fill_between(x, lower, upper, alpha=0.20, label='95% PI' if k == 1 else None)
    ax.set_title(t)
    ax.set_ylabel('Value')
    if k == 1:
        ax.legend(frameon=False, ncol=3)
plt.xlabel('Holdout sample index')
savefig('Fig3_6E_prediction_intervals_examples.png')

