"""Generated from the supplied multisystem Vis-NIR analysis notebook.

This module is intended to support the English, GitHub-ready notebooks.
"""
from visnir_soft_sensing.section36_transfer_uncertainty import *  # noqa: F401,F403

# ============================================================
# 3.7.1 System-stratified performance analysis
# ============================================================
def metrics_by_system_target(pred_df):
    rows = []
    for (system, target), g in pred_df.groupby(['System', 'Parameter']):
        if len(g) < 3:
            continue
        rows.append({
            'System': system,
            'Parameter': target,
            'ParameterType': 'Common' if target in COMMON_TARGETS else 'System-specific',
            'n': int(len(g)),
            'R2': safe_r2(g['Measured'].values, g['Predicted'].values),
            'RMSE': rmse(g['Measured'].values, g['Predicted'].values),
            'MAE': safe_mae(g['Measured'].values, g['Predicted'].values),
            'MAPE_percent': safe_mape(g['Measured'].values, g['Predicted'].values)
        })
    return pd.DataFrame(rows)

system_target_metrics = metrics_by_system_target(holdout_full['predictions'])
display(system_target_metrics)
system_target_metrics.to_csv(TABLE_DIR / '3_7_metrics_by_system_and_target.csv', index=False, encoding='utf-8-sig')

system_summary = system_target_metrics.groupby('System').agg(
    Mean_R2=('R2', 'mean'), Mean_RMSE=('RMSE', 'mean'), n_targets=('Parameter', 'nunique')
).reset_index()
display(system_summary)
system_summary.to_csv(TABLE_DIR / '3_7_metrics_by_system_summary.csv', index=False, encoding='utf-8-sig')

# Figure 3.7A: system-by-target R2 heatmap.
heat_sys = system_target_metrics.pivot_table(index='Parameter', columns='System', values='R2').reindex(TARGET_NAMES)
plt.figure(figsize=(7.8, 6.2))
im = plt.imshow(heat_sys.values, aspect='auto', vmin=-0.5, vmax=1.0, cmap='coolwarm')
plt.colorbar(im, label='R²')
plt.xticks(range(len(heat_sys.columns)), heat_sys.columns)
plt.yticks(range(len(heat_sys.index)), heat_sys.index)
plt.title('System-stratified R² of the final Transformer model')
for i in range(heat_sys.shape[0]):
    for j in range(heat_sys.shape[1]):
        v = heat_sys.values[i, j]
        if np.isfinite(v):
            plt.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7)
savefig('Fig3_7A_system_parameter_R2_heatmap.png')

# Figure 3.7B: mean R2 and RMSE by system.
fig, ax1 = plt.subplots(figsize=(7.0, 4.5))
ax1.bar(system_summary['System'], system_summary['Mean_R2'], alpha=0.75)
ax1.set_ylabel('Mean R²')
ax1.set_xlabel('System')
ax2 = ax1.twinx()
ax2.plot(system_summary['System'], system_summary['Mean_RMSE'], marker='o')
ax2.set_ylabel('Mean RMSE')
plt.title('System-level performance summary')
savefig('Fig3_7B_system_level_performance_summary.png')

# ============================================================
# 3.7.2 Key-wavelength analysis using gradient saliency, PLS coefficients, and spectral assignments
# ============================================================
def gradient_saliency(model, scaler_x, scaler_y, X, S, target_index, max_samples=128):
    model.eval()
    if len(X) > max_samples:
        use = np.random.default_rng(SEED).choice(np.arange(len(X)), size=max_samples, replace=False)
    else:
        use = np.arange(len(X))
    Xz = scaler_x.transform(X[use]).astype(np.float32)
    xb = torch.tensor(Xz, dtype=torch.float32, device=DEVICE, requires_grad=True)
    sb = torch.tensor(S[use], dtype=torch.long, device=DEVICE)
    out, _ = model(xb, sb)
    # Saliency quantifies local output sensitivity to standardized wavelength inputs.
    score = out[:, target_index].sum()
    model.zero_grad()
    score.backward()
    grad = xb.grad.detach().cpu().numpy()
    imp = np.mean(np.abs(grad), axis=0)
    return imp / (np.nanmax(imp) + 1e-12)


def pls_coefficient_importance(X, Y, M, target_index):
    mask = M[:, target_index] > 0
    if mask.sum() < 10:
        return np.full(X.shape[1], np.nan)
    nlv = min(15 if FAST_RUN else 30, max(2, mask.sum() // 5), X.shape[1])
    pls = PLSRegression(n_components=nlv)
    scaler = StandardScaler().fit(X[mask])
    Xz = scaler.transform(X[mask])
    pls.fit(Xz, Y[mask, target_index])
    coef = np.abs(np.asarray(pls.coef_).reshape(-1))
    return coef / (np.nanmax(coef) + 1e-12)


def nir_assignment(w):
    """Provide approximate NIR band assignments that can be refined for the instrument range."""
    w = float(w)
    if 900 <= w <= 1050:
        return 'O-H second overtone / water and carbohydrates'
    if 1050 < w <= 1250:
        return 'C-H second overtone / carbohydrates, lipids and biomass'
    if 1250 < w <= 1450:
        return 'C-H combination and O-H related broad bands'
    if 1450 < w <= 1600:
        return 'O-H first overtone / water, sugars and polysaccharides'
    if 1600 < w <= 1750:
        return 'C-H first overtone / lipids, proteins and products'
    return 'Broad NIR region / matrix scattering and overlapping bands'

importance_rows = []
importance_curves = {}
# Use the first ensemble member for saliency; averaging across members is recommended for final analysis.
explain_model = models[0]
explain_sx = scalers_x[0]
explain_sy = scalers_y[0]
for j, t in enumerate(TARGET_NAMES):
    if M_holdout[:, j].sum() < 3:
        continue
    try:
        sal = gradient_saliency(explain_model, explain_sx, explain_sy, X_holdout, S_holdout, j)
    except Exception as e:
        print('Saliency failed:', t, e)
        continue
    pls_imp = pls_coefficient_importance(X_cal, Y_cal, M_cal, j)
    # Combine deep-model gradients with linear PLS importance.
    if np.all(~np.isfinite(pls_imp)):
        combined = sal
    else:
        combined = 0.7 * sal + 0.3 * np.nan_to_num(pls_imp)
    combined = combined / (np.nanmax(combined) + 1e-12)
    importance_curves[t] = {'Saliency': sal, 'PLS': pls_imp, 'Combined': combined}
    top_idx = np.argsort(combined)[-30:][::-1]
    for rank, k in enumerate(top_idx, 1):
        importance_rows.append({
            'Parameter': t,
            'Rank': rank,
            'Wavelength': float(wavelengths[k]),
            'Gradient_saliency': float(sal[k]),
            'PLS_importance': float(pls_imp[k]) if np.isfinite(pls_imp[k]) else np.nan,
            'Combined_importance': float(combined[k]),
            'Tentative_assignment': nir_assignment(wavelengths[k])
        })
importance_df = pd.DataFrame(importance_rows)
display(importance_df.head(40))
importance_df.to_csv(TABLE_DIR / '3_7_key_wavelengths_importance_table.csv', index=False, encoding='utf-8-sig')

# Figure 3.7C: wavelength-importance curves.
plot_targets = list(importance_curves.keys())[:min(8, len(importance_curves))]
plt.figure(figsize=(8.4, 2.4 * len(plot_targets)))
for i, t in enumerate(plot_targets, 1):
    ax = plt.subplot(len(plot_targets), 1, i)
    ax.plot(wavelengths, importance_curves[t]['Combined'], linewidth=1.4, label='Combined importance')
    ax.plot(wavelengths, importance_curves[t]['Saliency'], linewidth=0.9, alpha=0.65, label='Gradient saliency')
    ax.set_ylabel(t)
    ax.set_ylim(0, 1.05)
    if i == 1:
        ax.legend(frameon=False, fontsize=8, ncol=2)
    if i == len(plot_targets):
        ax.set_xlabel('Wavelength')
plt.suptitle('Key wavelength importance curves')
savefig('Fig3_7C_key_wavelength_importance_curves.png')

# Figure 3.7D: top wavelengths by target.
plt.figure(figsize=(8.2, 5.0))
for t in plot_targets:
    sub = importance_df[(importance_df['Parameter'] == t) & (importance_df['Rank'] <= 10)]
    plt.scatter(sub['Wavelength'], [t]*len(sub), s=30, alpha=0.8)
plt.xlabel('Wavelength')
plt.ylabel('Parameter')
plt.title('Top-10 key wavelengths by target')
savefig('Fig3_7D_top10_key_wavelengths_by_parameter.png')

# Table 3.7E: band-level contribution summary.
bands = [(900,1050), (1050,1250), (1250,1450), (1450,1600), (1600,1750), (1750,2500)]
band_rows = []
for t, curves in importance_curves.items():
    imp = curves['Combined']
    for lo, hi in bands:
        mask = (wavelengths >= lo) & (wavelengths < hi)
        if mask.sum() == 0:
            continue
        band_rows.append({
            'Parameter': t,
            'Band': f'{lo}-{hi}',
            'Mean_importance': float(np.mean(imp[mask])),
            'Max_importance': float(np.max(imp[mask])),
            'Assignment': nir_assignment((lo+hi)/2)
        })
band_df = pd.DataFrame(band_rows)
display(band_df.head(20))
band_df.to_csv(TABLE_DIR / '3_7_band_level_importance_summary.csv', index=False, encoding='utf-8-sig')

# Figure 3.7E: spectral-band importance heatmap.
band_heat = band_df.pivot_table(index='Parameter', columns='Band', values='Mean_importance').reindex(TARGET_NAMES)
plt.figure(figsize=(8.6, 5.8))
im = plt.imshow(band_heat.values, aspect='auto', vmin=0, vmax=np.nanmax(band_heat.values), cmap='viridis')
plt.colorbar(im, label='Mean importance')
plt.xticks(range(len(band_heat.columns)), band_heat.columns, rotation=35, ha='right')
plt.yticks(range(len(band_heat.index)), band_heat.index)
plt.title('Band-level importance summary')
savefig('Fig3_7E_band_level_importance_heatmap.png')

