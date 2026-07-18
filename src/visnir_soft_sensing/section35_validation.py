"""Generated from the supplied multisystem Vis-NIR analysis notebook.

This module is intended to support the English, GitHub-ready notebooks.
"""
from visnir_soft_sensing.section34_transformer import *  # noqa: F401,F403

# ============================================================
# 3.5.1 Unified experiment runner with ablation switches
# ============================================================
def build_augmented_training_set_for_split(Xtr0, Str, Ytr, Mtr, cfg: ModelConfig, seed=SEED):
    """Implementation details and numerical safeguards.

    Implementation note.
    Implementation note.
    """
    if not cfg.use_wgan:
        return Xtr0, Str, Ytr, Mtr
    G_tmp, scaler_tmp, _, noise_dim_tmp = train_wgan_gp(Xtr0, Str, ratio=WGAN_RATIO, seed=seed)
    fake_list, fake_sys = [], []
    for sid in sorted(np.unique(Str)):
        n_real = int(np.sum(Str == sid))
        n_gen = max(1, n_real * WGAN_RATIO)
        Xf = generate_wgan_spectra(G_tmp, scaler_tmp, np.full(n_gen, sid), n_gen, noise_dim_tmp, seed=seed + int(sid) + 100)
        fake_list.append(Xf)
        fake_sys.extend([sid] * n_gen)
    Xf_all = np.vstack(fake_list).astype(np.float32)
    Sf_all = np.array(fake_sys, dtype=int)

    Yf = np.full((len(Xf_all), len(TARGET_NAMES)), np.nan, dtype=np.float32)
    Mf = np.zeros_like(Yf, dtype=np.float32)
    for sid in sorted(np.unique(Sf_all)):
        real_idx = np.where(Str == sid)[0]
        fake_idx = np.where(Sf_all == sid)[0]
        k_nn = min(3, len(real_idx))
        if k_nn < 1:
            continue
        nbrs = NearestNeighbors(n_neighbors=k_nn).fit(Xtr0[real_idx])
        _, nei = nbrs.kneighbors(Xf_all[fake_idx])
        for loc, neigh_local in zip(fake_idx, nei):
            neigh_global = real_idx[neigh_local]
            Yf[loc] = np.nanmedian(Ytr[neigh_global], axis=0)
            Mf[loc] = (np.nanmean(Mtr[neigh_global], axis=0) > 0.5).astype(np.float32)
    return (
        np.vstack([Xtr0, Xf_all]).astype(np.float32),
        np.concatenate([Str, Sf_all]).astype(int),
        np.vstack([Ytr, Yf]).astype(np.float32),
        np.vstack([Mtr, Mf]).astype(np.float32),
    )


def run_transformer_experiment(cal_idx, val_idx, test_idx, cfg: ModelConfig, experiment_name='Full', seed=SEED, loso_unknown_test=False):
    # Prepare the training, validation, and test arrays.
    Xtr0, Xva0, Xte0 = X_proc[cal_idx], X_proc[val_idx], X_proc[test_idx]
    Ytr, Yva, Yte = Y_raw[cal_idx], Y_raw[val_idx], Y_raw[test_idx]
    Mtr, Mva, Mte = M_raw[cal_idx], M_raw[val_idx], M_raw[test_idx]
    Str, Sva, Ste = S_raw[cal_idx], S_raw[val_idx], S_raw[test_idx].copy()
    if loso_unknown_test:
        Ste = np.full_like(Ste, UNKNOWN_SYSTEM_ID)

    # Optional WGAN augmentation is fitted only on the current training split.
    Xtr, Str2, Ytr2, Mtr2 = build_augmented_training_set_for_split(Xtr0, Str, Ytr, Mtr, cfg, seed=seed)

    models_i, sx_i, sy_i, log_list = [], [], [], []
    n_ens = cfg.n_ensemble
    for k in range(n_ens):
        m, sx, sy, log = train_transformer_single(Xtr, Str2, Ytr2, Mtr2, Xva0, Sva, Yva, Mva, cfg, seed=seed+k)
        log.insert(0, 'SeedIndex', k)
        log.insert(0, 'Experiment', experiment_name)
        models_i.append(m); sx_i.append(sx); sy_i.append(sy); log_list.append(log)
    val_mean, val_std, val_all, _ = ensemble_transformer_predict(models_i, sx_i, sy_i, Xva0, Sva)
    test_mean, test_std, test_all, test_feat = ensemble_transformer_predict(models_i, sx_i, sy_i, Xte0, Ste)

    final_pred = test_mean.copy()
    stack_info = pd.DataFrame()
    if cfg.use_stacking:
        final_pred, stack_info = fit_stacking_predictions(Xtr0, Ytr, Mtr, Xva0, Yva, Mva, Xte0, val_mean, test_mean)

    metrics_target = metrics_by_target(Yte, final_pred, Mte, experiment_name, 'Test')
    summary = pd.DataFrame([{
        'Experiment': experiment_name,
        'n_train': len(cal_idx),
        'n_val': len(val_idx),
        'n_test': len(test_idx),
        'Mean_R2': float(metrics_target['R2'].mean()),
        'Common_R2': float(metrics_target.loc[metrics_target['ParameterType']=='Common', 'R2'].mean()),
        'Specific_R2': float(metrics_target.loc[metrics_target['ParameterType']=='System-specific', 'R2'].mean()),
        'Mean_RMSE': float(metrics_target['RMSE'].mean()),
        'Mean_MAE': float(metrics_target['MAE'].mean())
    }])

    pred_rows = []
    for ii, global_idx in enumerate(test_idx):
        for j, t in enumerate(TARGET_NAMES):
            if Mte[ii, j] > 0:
                pred_rows.append({
                    'Experiment': experiment_name,
                    'SampleId': meta.iloc[global_idx]['SampleId'],
                    'System': meta.iloc[global_idx]['System'],
                    'Parameter': t,
                    'Measured': float(Yte[ii, j]),
                    'Predicted': float(final_pred[ii, j]),
                    'TransformerMean': float(test_mean[ii, j]),
                    'EnsembleStd': float(test_std[ii, j]),
                    'EnsembleVariance': float(test_std[ii, j] ** 2),
                    'Residual': float(final_pred[ii, j] - Yte[ii, j])
                })
    pred_df = pd.DataFrame(pred_rows)
    log_df = pd.concat(log_list, ignore_index=True)
    return {'summary': summary, 'metrics': metrics_target, 'predictions': pred_df, 'logs': log_df, 'stack_info': stack_info}

# Evaluate the complete model on the holdout set.
holdout_full = run_transformer_experiment(cal_idx, val_idx, holdout_idx, full_cfg, experiment_name='Full_holdout', seed=SEED)
display(holdout_full['summary'])
display(holdout_full['metrics'])
holdout_full['summary'].to_csv(TABLE_DIR / '3_5_full_holdout_summary.csv', index=False, encoding='utf-8-sig')
holdout_full['metrics'].to_csv(TABLE_DIR / '3_5_full_holdout_metrics_by_target.csv', index=False, encoding='utf-8-sig')
holdout_full['predictions'].to_csv(TABLE_DIR / '3_5_full_holdout_predictions.csv', index=False, encoding='utf-8-sig')

# ============================================================
# 3.5.2 Ablation of WGAN-GP, system embedding, CORAL, dynamic task weights, EMA, and stacking
# ============================================================
ablation_settings = [
    ('Full', {}),
    ('w/o WGAN-GP', {'use_wgan': False}),
    ('w/o System Embedding', {'use_system_embedding': False}),
    ('w/o CORAL', {'use_coral': False}),
    ('w/o Dynamic Task Weight', {'use_dynamic_task_weights': False}),
    ('w/o EMA', {'use_ema': False}),
    ('w/o Stacking', {'use_stacking': False}),
]

ablation_summaries = []
ablation_metrics = []
ablation_predictions = []
for exp_name, changes in ablation_settings:
    print('\n' + '='*80)
    print('Ablation:', exp_name)
    cfg_i = replace(full_cfg, **changes)
    res = run_transformer_experiment(cal_idx, val_idx, holdout_idx, cfg_i, experiment_name=exp_name, seed=SEED+10)
    ablation_summaries.append(res['summary'])
    ablation_metrics.append(res['metrics'])
    ablation_predictions.append(res['predictions'])

ablation_summary_df = pd.concat(ablation_summaries, ignore_index=True)
ablation_metric_df = pd.concat(ablation_metrics, ignore_index=True)
ablation_pred_df = pd.concat(ablation_predictions, ignore_index=True)
full_row = ablation_summary_df[ablation_summary_df['Experiment'] == 'Full'].iloc[0]
for col in ['Mean_R2', 'Common_R2', 'Specific_R2']:
    ablation_summary_df[f'Delta_{col}_vs_Full'] = ablation_summary_df[col] - full_row[col]
ablation_summary_df['Delta_Mean_RMSE_vs_Full'] = ablation_summary_df['Mean_RMSE'] - full_row['Mean_RMSE']

display(ablation_summary_df)
ablation_summary_df.to_csv(TABLE_DIR / '3_5_ablation_summary.csv', index=False, encoding='utf-8-sig')
ablation_metric_df.to_csv(TABLE_DIR / '3_5_ablation_metrics_by_target.csv', index=False, encoding='utf-8-sig')
ablation_pred_df.to_csv(TABLE_DIR / '3_5_ablation_predictions.csv', index=False, encoding='utf-8-sig')

# Figure 3.5A: overall ablation performance.
plt.figure(figsize=(8.2, 4.8))
x = np.arange(len(ablation_summary_df))
plt.bar(x - 0.25, ablation_summary_df['Common_R2'], width=0.25, label='Common R²')
plt.bar(x, ablation_summary_df['Specific_R2'], width=0.25, label='Specific R²')
plt.bar(x + 0.25, ablation_summary_df['Mean_R2'], width=0.25, label='Mean R²')
plt.xticks(x, ablation_summary_df['Experiment'], rotation=35, ha='right')
plt.ylabel('Holdout R²')
plt.title('Ablation study of the improved Transformer framework')
plt.legend(frameon=False)
savefig('Fig3_5A_ablation_common_specific_mean_R2.png')

# Figure 3.5B: performance loss after removing each module.
plot_ab = ablation_summary_df[ablation_summary_df['Experiment'] != 'Full'].copy()
plt.figure(figsize=(7.4, 4.8))
plt.bar(plot_ab['Experiment'], -plot_ab['Delta_Mean_R2_vs_Full'])
plt.ylabel('R² decrease relative to full model')
plt.xticks(rotation=35, ha='right')
plt.title('Module contribution quantified by ablation')
savefig('Fig3_5B_ablation_R2_drop.png')

# Figure 3.5C: target-level ablation heatmap.
heat_ab = ablation_metric_df.pivot_table(index='Parameter', columns='Model', values='R2').reindex(TARGET_NAMES)
plt.figure(figsize=(10.2, 6.2))
im = plt.imshow(heat_ab.values, aspect='auto', vmin=-0.5, vmax=1.0, cmap='coolwarm')
plt.colorbar(im, label='R²')
plt.xticks(range(len(heat_ab.columns)), heat_ab.columns, rotation=35, ha='right')
plt.yticks(range(len(heat_ab.index)), heat_ab.index)
plt.title('Target-wise R² in ablation experiments')
savefig('Fig3_5C_ablation_target_heatmap.png')

