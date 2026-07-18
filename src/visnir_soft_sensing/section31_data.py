"""Generated from the supplied multisystem Vis-NIR analysis notebook.

This module is intended to support the English, GitHub-ready notebooks.
"""
from visnir_soft_sensing.config import *  # noqa: F401,F403

# ============================================================
# 3.1.1 Data loading, common-wavelength alignment, and target mapping
# ============================================================
def is_numeric_col(x):
    try:
        float(str(x))
        return True
    except Exception:
        return False


def get_value_by_prefix(row: pd.Series, prefixes: List[str]):
    for p in prefixes:
        for col in row.index:
            if str(col).lower().startswith(p.lower()):
                return row[col]
    return np.nan


def map_targets(system: str, row: pd.Series):
    """Map source reference columns from all systems to TARGET_NAMES."""
    out = {k: np.nan for k in TARGET_NAMES}
    # Common process parameters
    out['RS_gL'] = get_value_by_prefix(row, ['RSReference'])
    out['TS_gL'] = get_value_by_prefix(row, ['TSReference'])
    nh4 = get_value_by_prefix(row, ['NH4Reference'])
    # Convert NH4 from g/L to mg/L when required by the source column name.
    nh4_cols = [c for c in row.index if str(c).lower().startswith('nh4reference')]
    if len(nh4_cols) and '(g/l)' in str(nh4_cols[0]).lower():
        nh4 = nh4 * 1000 if pd.notna(nh4) else np.nan
    out['NH4_mgL'] = nh4
    out['Biomass'] = get_value_by_prefix(row, ['BiomassReference'])
    out['Glu_gL'] = get_value_by_prefix(row, ['GluReference'])

    # System-specific parameters
    if system == 'Lin':
        out['Lin_Titer_mgL'] = get_value_by_prefix(row, ['TiterReference'])
    elif system == 'GM':
        out['GM_Titer_gL'] = get_value_by_prefix(row, ['TiterReference'])
    elif system == 'SLs':
        out['SLs_gL'] = get_value_by_prefix(row, ['SLsReference'])
        out['Oil_g'] = get_value_by_prefix(row, ['OilReference'])
    elif system == 'CAT':
        out['CAT_UmL'] = get_value_by_prefix(row, ['catReference', 'CATReference'])
    return out


def infer_sample_id(row, i):
    for key in ['SampleId', 'SampleID', 'sample', 'Sample', '编号', '样本编号']:
        if key in row.index and pd.notna(row[key]):
            return str(row[key])
    return f'Sample_{i+1:04d}'


def infer_time(row, i):
    for key in ['Time', 'time', 'Time(h)', 'time(h)', 'Fermentation time', '发酵时间', '时间']:
        if key in row.index and pd.notna(row[key]):
            return row[key]
    return i


def extract_group_id(sample_id: str, system: str):
    s = str(sample_id)
    patterns = [r'(batch\s*\d+)', r'(Batch\s*\d+)', r'(B\d+)', r'(批次\s*\d+)', r'(\d+)[-_]\d+$']
    for p in patterns:
        m = re.search(p, s)
        if m:
            return f'{system}_{m.group(1)}'
    return f'{system}_{sample_id}'


def load_multisystem_spectra(excel_path: Path, systems=SYSTEMS):
    xls = pd.ExcelFile(excel_path)
    wave_sets = []
    sheet_wave_cols = {}

    for system in systems:
        if system not in xls.sheet_names:
            raise ValueError(f'Worksheet not found: {system}; Available worksheets: {xls.sheet_names}')
        df0 = pd.read_excel(xls, sheet_name=system, nrows=1)
        wcols = [c for c in df0.columns if is_numeric_col(c)]
        waves = np.array([float(str(c)) for c in wcols], dtype=np.float32)
        sheet_wave_cols[system] = dict(zip(np.round(waves, 6), wcols))
        wave_sets.append(set(np.round(waves, 6)))

    common_waves = np.array(sorted(set.intersection(*wave_sets)), dtype=np.float32)
    if len(common_waves) == 0:
        raise ValueError('No common wavelength columns were found across the four systems. Check the Excel headers.')

    X_rows, Y_rows, M_rows, meta_rows = [], [], [], []
    overview_rows = []
    for system in systems:
        df = pd.read_excel(xls, sheet_name=system)
        use_cols = [sheet_wave_cols[system][float(np.round(w, 6))] for w in common_waves]
        Xs = df[use_cols].apply(pd.to_numeric, errors='coerce').values.astype(np.float32)
        for i, row in df.iterrows():
            target_map = map_targets(system, row)
            y = np.array([target_map[t] for t in TARGET_NAMES], dtype=np.float32)
            m = np.isfinite(y).astype(np.float32)
            sid = infer_sample_id(row, i)
            X_rows.append(Xs[i])
            Y_rows.append(y)
            M_rows.append(m)
            meta_rows.append({
                'System': system,
                'SystemId': SYSTEM_TO_ID[system],
                'SampleId': sid,
                'GroupId': extract_group_id(sid, system),
                'Order': i,
                'Time': infer_time(row, i)
            })
        overview_rows.append({
            'System': system,
            'Samples': int(len(df)),
            'Original_wavelengths': int(len(sheet_wave_cols[system])),
            'Common_wavelengths': int(len(common_waves)),
            'Reference_columns': ', '.join([str(c) for c in df.columns if 'Reference' in str(c)])
        })

    X = np.vstack(X_rows).astype(np.float32)
    Y = np.vstack(Y_rows).astype(np.float32)
    M = np.vstack(M_rows).astype(np.float32)
    meta = pd.DataFrame(meta_rows)
    overview = pd.DataFrame(overview_rows)
    return X, Y, M, meta, common_waves, overview

X_raw, Y_raw, M_raw, meta, wavelengths, overview = load_multisystem_spectra(DATA_PATH)
print('X_raw:', X_raw.shape)
print('Y_raw:', Y_raw.shape)
print('Common wavelengths:', len(wavelengths), wavelengths[:3], '...', wavelengths[-3:])
display(overview)
overview.to_csv(TABLE_DIR / '3_1_dataset_overview.csv', index=False, encoding='utf-8-sig')

presence = []
for j, t in enumerate(TARGET_NAMES):
    for s in SYSTEMS:
        idx = meta['System'].values == s
        presence.append({'System': s, 'Parameter': t, 'n_labeled': int(M_raw[idx, j].sum()), 'coverage': float(M_raw[idx, j].mean())})
presence_df = pd.DataFrame(presence)
display(presence_df.pivot(index='Parameter', columns='System', values='n_labeled'))
presence_df.to_csv(TABLE_DIR / '3_1_parameter_label_coverage.csv', index=False, encoding='utf-8-sig')

# ============================================================
# 3.1.2 Fermentation-parameter statistics, distributions, and correlations
# ============================================================
def summarize_targets(Y, M, targets=TARGET_NAMES):
    rows = []
    for j, t in enumerate(targets):
        mask = M[:, j] > 0
        yy = Y[mask, j]
        if len(yy) == 0:
            continue
        rows.append({
            'Parameter': t,
            'Type': 'Common' if t in COMMON_TARGETS else 'System-specific',
            'n': int(len(yy)),
            'missing_rate': float(1 - len(yy) / len(Y)),
            'min': float(np.nanmin(yy)),
            'p10': float(np.nanpercentile(yy, 10)),
            'median': float(np.nanmedian(yy)),
            'mean': float(np.nanmean(yy)),
            'p90': float(np.nanpercentile(yy, 90)),
            'max': float(np.nanmax(yy)),
            'std': float(np.nanstd(yy)),
            'skewness': float(skew(yy)) if len(yy) > 2 else np.nan,
        })
    return pd.DataFrame(rows)

summary_df = summarize_targets(Y_raw, M_raw)
display(summary_df)
summary_df.to_csv(TABLE_DIR / '3_1_target_summary_statistics.csv', index=False, encoding='utf-8-sig')

# Figure 3.1A: sample counts and label coverage across systems.
plt.figure(figsize=(6.8, 4.2))
counts = meta['System'].value_counts().reindex(SYSTEMS)
plt.bar(counts.index, counts.values)
plt.ylabel('Number of spectra')
plt.xlabel('Fermentation system')
plt.title('Sample size by fermentation system')
savefig('Fig3_1A_sample_size_by_system.png')

# Figure 3.1B: target-label availability heatmap.
coverage_mat = presence_df.pivot(index='Parameter', columns='System', values='coverage').reindex(TARGET_NAMES)
plt.figure(figsize=(6.8, 5.8))
im = plt.imshow(coverage_mat.values, aspect='auto', vmin=0, vmax=1)
plt.colorbar(im, label='Label coverage')
plt.xticks(range(len(SYSTEMS)), SYSTEMS)
plt.yticks(range(len(TARGET_NAMES)), TARGET_NAMES)
plt.title('Target label coverage across systems')
for i in range(coverage_mat.shape[0]):
    for j in range(coverage_mat.shape[1]):
        plt.text(j, i, f'{coverage_mat.values[i,j]:.2f}', ha='center', va='center', fontsize=8)
savefig('Fig3_1B_target_coverage_heatmap.png')

# Figure 3.1C: target distributions.
valid_targets = [t for j, t in enumerate(TARGET_NAMES) if M_raw[:, j].sum() >= 3]
ncols = 3
nrows = int(np.ceil(len(valid_targets) / ncols))
plt.figure(figsize=(ncols * 4.2, nrows * 3.2))
for k, t in enumerate(valid_targets, 1):
    j = TARGET_NAMES.index(t)
    ax = plt.subplot(nrows, ncols, k)
    for s in SYSTEMS:
        idx = (meta['System'].values == s) & (M_raw[:, j] > 0)
        if idx.sum() > 0:
            ax.hist(Y_raw[idx, j], bins=16, alpha=0.45, label=s)
    ax.set_title(t)
    ax.set_xlabel('Reference value')
    ax.set_ylabel('Frequency')
    if k == 1:
        ax.legend(frameon=False, fontsize=8)
savefig('Fig3_1C_reference_value_distributions.png')

# Figure 3.1D: pairwise target correlations using valid observations.
Y_df = pd.DataFrame(Y_raw, columns=TARGET_NAMES)
corr = Y_df.corr(method='spearman', min_periods=8)
corr.to_csv(TABLE_DIR / '3_1_spearman_target_correlation.csv', encoding='utf-8-sig')
plt.figure(figsize=(7.6, 6.6))
im = plt.imshow(corr.values, vmin=-1, vmax=1, cmap='coolwarm')
plt.colorbar(im, label='Spearman correlation')
plt.xticks(range(len(TARGET_NAMES)), TARGET_NAMES, rotation=60, ha='right')
plt.yticks(range(len(TARGET_NAMES)), TARGET_NAMES)
plt.title('Pairwise correlation among fermentation parameters')
savefig('Fig3_1D_target_correlation_heatmap.png')

# ============================================================
# 3.1.3 Raw spectra, system-level mean spectra, PCA, and t-SNE
# ============================================================
# Figure 3.1E: raw spectra colored by cultivation system.
plt.figure(figsize=(8.2, 5.2))
for s in SYSTEMS:
    idx = np.where(meta['System'].values == s)[0]
    if len(idx) == 0:
        continue
    # Subsample spectra for readable visualization.
    choose = np.random.default_rng(SEED).choice(idx, size=min(60, len(idx)), replace=False)
    plt.plot(wavelengths, X_raw[choose].T, alpha=0.08)
    plt.plot(wavelengths, X_raw[idx].mean(axis=0), linewidth=2.4, label=f'{s} mean')
plt.xlabel('Wavelength')
plt.ylabel('Absorbance / intensity')
plt.title('Raw spectra and system-level mean spectra')
plt.legend(frameon=False)
savefig('Fig3_1E_raw_spectra_by_system.png')

# Figure 3.1F: mean spectra with standard-deviation bands.
plt.figure(figsize=(8.2, 5.2))
for s in SYSTEMS:
    idx = meta['System'].values == s
    mu = X_raw[idx].mean(axis=0)
    sd = X_raw[idx].std(axis=0)
    plt.plot(wavelengths, mu, label=s, linewidth=2)
    plt.fill_between(wavelengths, mu - sd, mu + sd, alpha=0.12)
plt.xlabel('Wavelength')
plt.ylabel('Mean spectra ± SD')
plt.title('System-dependent spectral variability')
plt.legend(frameon=False)
savefig('Fig3_1F_mean_sd_spectra.png')

# Standardize spectra before PCA and t-SNE to reduce scale effects.
X_scaled_for_vis = StandardScaler().fit_transform(X_raw)
pca = PCA(n_components=2, random_state=SEED)
Z_pca = pca.fit_transform(X_scaled_for_vis)
pca_df = meta.copy()
pca_df['PC1'] = Z_pca[:, 0]
pca_df['PC2'] = Z_pca[:, 1]
pca_df.to_csv(TABLE_DIR / '3_1_pca_scores.csv', index=False, encoding='utf-8-sig')

plt.figure(figsize=(6.5, 5.4))
for s in SYSTEMS:
    idx = pca_df['System'].values == s
    plt.scatter(pca_df.loc[idx, 'PC1'], pca_df.loc[idx, 'PC2'], s=24, alpha=0.75, label=s)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
plt.title('PCA score plot of multi-system spectra')
plt.legend(frameon=False)
savefig('Fig3_1G_PCA_system_distribution.png')

if len(X_raw) <= 1200:
    tsne = TSNE(n_components=2, random_state=SEED, init='pca', learning_rate='auto', perplexity=min(30, max(5, len(X_raw)//20)))
    Z_tsne = tsne.fit_transform(X_scaled_for_vis)
    tsne_df = meta.copy()
    tsne_df['tSNE1'] = Z_tsne[:, 0]
    tsne_df['tSNE2'] = Z_tsne[:, 1]
    tsne_df.to_csv(TABLE_DIR / '3_1_tsne_scores.csv', index=False, encoding='utf-8-sig')
    plt.figure(figsize=(6.5, 5.4))
    for s in SYSTEMS:
        idx = tsne_df['System'].values == s
        plt.scatter(tsne_df.loc[idx, 'tSNE1'], tsne_df.loc[idx, 'tSNE2'], s=24, alpha=0.75, label=s)
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.title('t-SNE embedding of multi-system spectra')
    plt.legend(frameon=False)
    savefig('Fig3_1H_tSNE_system_distribution.png')
else:
    print('Dataset too large for default t-SNE; skipped.')

