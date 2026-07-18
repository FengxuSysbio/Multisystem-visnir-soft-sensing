"""Generated from the supplied multisystem Vis-NIR analysis notebook.

This module is intended to support the English, GitHub-ready notebooks.
"""
from visnir_soft_sensing.section31_data import *  # noqa: F401,F403

# ============================================================
# 3.2.1 Stratified split into calibration, validation, and 20% holdout sets
# ============================================================
def row_product_value(Y, M):
    product_idx = [TARGET_NAMES.index(t) for t in SPECIFIC_TARGETS]
    common_idx = [TARGET_NAMES.index(t) for t in COMMON_TARGETS]
    vals = np.full(Y.shape[0], np.nan, dtype=float)
    for i in range(Y.shape[0]):
        for j in product_idx + common_idx:
            if M[i, j] > 0:
                vals[i] = Y[i, j]
                break
    return vals


def make_strat_labels(meta, Y, M, n_bins=4):
    labels = np.array(meta['System'].values, dtype=object)
    prod = row_product_value(Y, M)
    for s in SYSTEMS:
        idx = np.where(meta['System'].values == s)[0]
        v = prod[idx]
        if np.sum(np.isfinite(v)) >= n_bins * 2 and np.nanstd(v) > 1e-8:
            try:
                bins = pd.qcut(v, q=n_bins, labels=False, duplicates='drop')
                for ii, b in zip(idx, bins):
                    labels[ii] = f'{s}_bin{b}'
            except Exception:
                labels[idx] = s
        else:
            labels[idx] = s
    # Fall back to system-level stratification for rare strata.
    counts = pd.Series(labels).value_counts()
    rare = set(counts[counts < 2].index)
    labels = np.array([meta.iloc[i]['System'] if lab in rare else lab for i, lab in enumerate(labels)], dtype=str)
    return labels


def stratified_split(meta, Y, M, holdout_size=0.20, val_size=0.20, seed=SEED):
    labels = make_strat_labels(meta, Y, M)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=holdout_size, random_state=seed)
    train_pool_idx, holdout_idx = next(sss.split(np.zeros(len(labels)), labels))
    labels_pool = labels[train_pool_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed+1)
    cal_local, val_local = next(sss2.split(np.zeros(len(labels_pool)), labels_pool))
    cal_idx = train_pool_idx[cal_local]
    val_idx = train_pool_idx[val_local]
    return np.array(cal_idx), np.array(val_idx), np.array(holdout_idx), labels

cal_idx, val_idx, holdout_idx, strat_labels = stratified_split(meta, Y_raw, M_raw)
S_raw = meta['SystemId'].values.astype(int)

split_df = pd.DataFrame({
    'Split': ['Calibration', 'Validation', 'Pseudo-independent holdout 20%'],
    'n': [len(cal_idx), len(val_idx), len(holdout_idx)],
    'System_counts': [dict(meta.iloc[idx]['System'].value_counts()) for idx in [cal_idx, val_idx, holdout_idx]]
})
display(split_df)
split_df.to_csv(TABLE_DIR / '3_2_data_split_overview.csv', index=False, encoding='utf-8-sig')

# Expose the split arrays for downstream analyses.
X_cal_raw, X_val_raw, X_holdout_raw = X_raw[cal_idx], X_raw[val_idx], X_raw[holdout_idx]
Y_cal, Y_val, Y_holdout = Y_raw[cal_idx], Y_raw[val_idx], Y_raw[holdout_idx]
M_cal, M_val, M_holdout = M_raw[cal_idx], M_raw[val_idx], M_raw[holdout_idx]
S_cal, S_val, S_holdout = S_raw[cal_idx], S_raw[val_idx], S_raw[holdout_idx]

# ============================================================
# 3.2.2 Spectral preprocessing library and method screening
# ============================================================
def snv(X, eps=1e-8):
    X = np.asarray(X, dtype=np.float32)
    return ((X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + eps)).astype(np.float32)


def msc(X, reference=None):
    X = np.asarray(X, dtype=np.float32)
    if reference is None:
        reference = X.mean(axis=0)
    out = np.zeros_like(X, dtype=np.float32)
    for i in range(X.shape[0]):
        coef = np.polyfit(reference, X[i], 1)
        out[i] = (X[i] - coef[1]) / (coef[0] + 1e-8)
    return out.astype(np.float32)


def sg_filter(X, window_length=15, polyorder=2, deriv=0):
    X = np.asarray(X, dtype=np.float32)
    wl = min(window_length, X.shape[1] - 1 if X.shape[1] % 2 == 0 else X.shape[1])
    if wl % 2 == 0:
        wl -= 1
    wl = max(wl, polyorder + 3)
    if wl % 2 == 0:
        wl += 1
    return savgol_filter(X, window_length=wl, polyorder=polyorder, deriv=deriv, axis=1).astype(np.float32)


def preprocess_all(X, method, reference=None):
    if method == 'raw':
        return X.astype(np.float32)
    if method == 'snv':
        return snv(X)
    if method == 'msc':
        return msc(X, reference=reference)
    if method == 'sg_smooth':
        return sg_filter(X, deriv=0)
    if method == 'sg_d1':
        return sg_filter(X, deriv=1)
    if method == 'sg_d2':
        return sg_filter(X, deriv=2)
    if method == 'snv_sg_d1':
        return sg_filter(snv(X), deriv=1)
    if method == 'msc_sg_d1':
        return sg_filter(msc(X, reference=reference), deriv=1)
    raise ValueError(method)


def fit_plsr_one_target(Xtr, ytr, Xte, n_components_max=20):
    nlv = min(n_components_max, max(2, Xtr.shape[0] // 5), Xtr.shape[1])
    model = make_pipeline(StandardScaler(), PLSRegression(n_components=nlv))
    model.fit(Xtr, ytr)
    return np.asarray(model.predict(Xte)).reshape(-1)

preprocess_methods = ['raw', 'snv', 'msc', 'sg_smooth', 'sg_d1', 'sg_d2', 'snv_sg_d1', 'msc_sg_d1']
prep_rows = []
for method in preprocess_methods:
    ref = X_cal_raw.mean(axis=0)
    Xtr = preprocess_all(X_cal_raw, method, reference=ref)
    Xva = preprocess_all(X_val_raw, method, reference=ref)
    target_r2 = []
    for j, t in enumerate(TARGET_NAMES):
        mask_tr = M_cal[:, j] > 0
        mask_va = M_val[:, j] > 0
        if mask_tr.sum() < 10 or mask_va.sum() < 3:
            continue
        try:
            pred = fit_plsr_one_target(Xtr[mask_tr], Y_cal[mask_tr, j], Xva[mask_va], n_components_max=10 if FAST_RUN else 30)
            target_r2.append(safe_r2(Y_val[mask_va, j], pred))
        except Exception as e:
            print('Preprocess benchmark failed:', method, t, e)
    prep_rows.append({'Preprocessing': method, 'Mean_validation_R2_PLS': float(np.nanmean(target_r2)), 'n_targets': len(target_r2)})

prep_df = pd.DataFrame(prep_rows).sort_values('Mean_validation_R2_PLS', ascending=False)
display(prep_df)
prep_df.to_csv(TABLE_DIR / '3_2_preprocessing_selection_by_pls.csv', index=False, encoding='utf-8-sig')
BEST_PREPROCESS = prep_df.iloc[0]['Preprocessing'] if len(prep_df) else 'snv_sg_d1'
print('Best preprocessing:', BEST_PREPROCESS)

plt.figure(figsize=(7.2, 4.4))
plt.bar(prep_df['Preprocessing'], prep_df['Mean_validation_R2_PLS'])
plt.xticks(rotation=35, ha='right')
plt.ylabel('Mean validation R² by PLS')
plt.title('Preprocessing selection based on PLS validation performance')
savefig('Fig3_2A_preprocessing_benchmark.png')

# Use the best preprocessing strategy for downstream modeling.
ref_spectrum = X_cal_raw.mean(axis=0)
X_proc = preprocess_all(X_raw, BEST_PREPROCESS, reference=ref_spectrum)
X_cal, X_val, X_holdout = X_proc[cal_idx], X_proc[val_idx], X_proc[holdout_idx]

# ============================================================
# 3.2.3 Conventional and deep-learning baselines: PLS, SVM, RF, ANN, 1D-CNN, and LSTM
# ============================================================
class TargetScaler:
    def __init__(self):
        self.center_ = None
        self.scale_ = None

    def fit(self, Y, M):
        center, scale = [], []
        for j in range(Y.shape[1]):
            mask = M[:, j] > 0
            yy = Y[mask, j]
            if len(yy) == 0:
                center.append(0.0)
                scale.append(1.0)
            else:
                med = float(np.nanmedian(yy))
                iqr = float(np.nanpercentile(yy, 75) - np.nanpercentile(yy, 25))
                if iqr < 1e-8:
                    iqr = float(np.nanstd(yy) + 1e-8)
                center.append(med)
                scale.append(iqr)
        self.center_ = np.array(center, dtype=np.float32)
        self.scale_ = np.array(scale, dtype=np.float32)
        return self

    def transform(self, Y):
        return ((Y - self.center_) / (self.scale_ + 1e-8)).astype(np.float32)

    def inverse_transform(self, Z):
        return (Z * (self.scale_ + 1e-8) + self.center_).astype(np.float32)


def metrics_by_target(Y_true, Y_pred, M_true, model_name, split_name='Holdout'):
    rows = []
    for j, t in enumerate(TARGET_NAMES):
        mask = (M_true[:, j] > 0) & np.isfinite(Y_pred[:, j])
        if mask.sum() < 3:
            continue
        rows.append({
            'Model': model_name,
            'Split': split_name,
            'Parameter': t,
            'ParameterType': 'Common' if t in COMMON_TARGETS else 'System-specific',
            'n': int(mask.sum()),
            'R2': safe_r2(Y_true[mask, j], Y_pred[mask, j]),
            'RMSE': rmse(Y_true[mask, j], Y_pred[mask, j]),
            'MAE': safe_mae(Y_true[mask, j], Y_pred[mask, j]),
            'MAPE_percent': safe_mape(Y_true[mask, j], Y_pred[mask, j])
        })
    return pd.DataFrame(rows)


def fit_classical_baselines(X_train, Y_train, M_train, X_test, Y_test, M_test):
    models = {
        'PLS': lambda n: make_pipeline(StandardScaler(), PLSRegression(n_components=n)),
        'SVM': lambda n: make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.05, gamma='scale')),
        'RF': lambda n: RandomForestRegressor(n_estimators=80 if FAST_RUN else 400, random_state=SEED, n_jobs=-1, min_samples_leaf=2),
        'ANN': lambda n: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(80,) if FAST_RUN else (256, 128), max_iter=300 if FAST_RUN else 1000, random_state=SEED, early_stopping=True))
    }
    all_pred = {}
    all_metrics = []
    for model_name, factory in models.items():
        pred = np.full_like(Y_test, np.nan, dtype=np.float32)
        for j, t in enumerate(TARGET_NAMES):
            mask_tr = M_train[:, j] > 0
            mask_te = M_test[:, j] > 0
            if mask_tr.sum() < 10 or mask_te.sum() < 3:
                continue
            try:
                nlv = min(12 if FAST_RUN else 30, max(2, mask_tr.sum() // 5), X_train.shape[1])
                mdl = factory(nlv)
                mdl.fit(X_train[mask_tr], Y_train[mask_tr, j])
                pred[mask_te, j] = np.asarray(mdl.predict(X_test[mask_te])).reshape(-1)
            except Exception as e:
                print(f'{model_name} failed on {t}: {e}')
        all_pred[model_name] = pred
        all_metrics.append(metrics_by_target(Y_test, pred, M_test, model_name, split_name='Holdout'))
    return all_pred, pd.concat(all_metrics, ignore_index=True)

class SpectraDataset(Dataset):
    def __init__(self, X, Yz, M, S=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Yz = torch.tensor(Yz, dtype=torch.float32)
        self.M = torch.tensor(M, dtype=torch.float32)
        self.S = torch.tensor(np.zeros(len(X)) if S is None else S, dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.Yz[idx], self.M[idx], self.S[idx]

class CNN1DRegressor(nn.Module):
    def __init__(self, n_targets):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(1)
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, n_targets))
    def forward(self, x, s=None):
        return self.head(self.net(x.unsqueeze(1)))

class LSTMRegressor(nn.Module):
    def __init__(self, n_targets, hidden=64):
        super().__init__()
        self.proj = nn.Linear(1, 32)
        self.lstm = nn.LSTM(32, hidden, batch_first=True, num_layers=1, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(hidden*2, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, n_targets))
    def forward(self, x, s=None):
        z = self.proj(x.unsqueeze(-1))
        out, _ = self.lstm(z)
        return self.head(out.mean(dim=1))


def masked_mse(pred, y, m):
    loss = ((pred - y) ** 2) * m
    return loss.sum() / (m.sum() + 1e-8)


def train_neural_baseline(model_kind, X_train, Y_train, M_train, X_val, Y_val, M_val, X_test, Y_test, M_test):
    scaler_x = StandardScaler().fit(X_train)
    Xtr = scaler_x.transform(X_train).astype(np.float32)
    Xva = scaler_x.transform(X_val).astype(np.float32)
    Xte = scaler_x.transform(X_test).astype(np.float32)
    scaler_y = TargetScaler().fit(Y_train, M_train)
    Ytrz = scaler_y.transform(Y_train)
    Yvaz = scaler_y.transform(Y_val)

    if model_kind == '1D-CNN':
        model = CNN1DRegressor(n_targets=len(TARGET_NAMES)).to(DEVICE)
    elif model_kind == 'LSTM':
        model = LSTMRegressor(n_targets=len(TARGET_NAMES), hidden=32 if FAST_RUN else 64).to(DEVICE)
    else:
        raise ValueError(model_kind)

    ds = SpectraDataset(Xtr, Ytrz, M_train)
    dl = DataLoader(ds, batch_size=64, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 8 if FAST_RUN else 80
    log = []
    for ep in range(epochs):
        model.train()
        losses = []
        for xb, yb, mb, sb in dl:
            xb, yb, mb = xb.to(DEVICE), yb.to(DEVICE), mb.to(DEVICE)
            opt.zero_grad()
            pred = model(xb)
            loss = masked_mse(pred, yb, mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        if (ep + 1) % max(1, epochs // 4) == 0:
            model.eval()
            with torch.no_grad():
                pv = model(torch.tensor(Xva, dtype=torch.float32, device=DEVICE)).cpu().numpy()
            val_loss = np.nanmean((pv - Yvaz) ** 2 * M_val)
            log.append({'Model': model_kind, 'Epoch': ep+1, 'TrainLoss': np.mean(losses), 'ValMaskedMSE': val_loss})
    model.eval()
    with torch.no_grad():
        pz = model(torch.tensor(Xte, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    pred = scaler_y.inverse_transform(pz)
    return pred, pd.DataFrame(log)

# Conventional regression models.
classical_pred, classical_metrics = fit_classical_baselines(X_cal, Y_cal, M_cal, X_holdout, Y_holdout, M_holdout)

# Deep-learning baselines.
cnn_pred, cnn_log = train_neural_baseline('1D-CNN', X_cal, Y_cal, M_cal, X_val, Y_val, M_val, X_holdout, Y_holdout, M_holdout)
lstm_pred, lstm_log = train_neural_baseline('LSTM', X_cal, Y_cal, M_cal, X_val, Y_val, M_val, X_holdout, Y_holdout, M_holdout)
neural_metrics = pd.concat([
    metrics_by_target(Y_holdout, cnn_pred, M_holdout, '1D-CNN', 'Holdout'),
    metrics_by_target(Y_holdout, lstm_pred, M_holdout, 'LSTM', 'Holdout')
], ignore_index=True)

baseline_metrics = pd.concat([classical_metrics, neural_metrics], ignore_index=True)
display(baseline_metrics)
baseline_metrics.to_csv(TABLE_DIR / '3_2_baseline_model_metrics_by_target.csv', index=False, encoding='utf-8-sig')

# Summary tables.
baseline_summary = baseline_metrics.groupby('Model').agg(
    Mean_R2=('R2', 'mean'), Mean_RMSE=('RMSE', 'mean'), Mean_MAE=('MAE', 'mean'), n_targets=('Parameter', 'nunique')
).reset_index().sort_values('Mean_R2', ascending=False)
display(baseline_summary)
baseline_summary.to_csv(TABLE_DIR / '3_2_baseline_model_summary.csv', index=False, encoding='utf-8-sig')

# ============================================================
# 3.2.4 Baseline-model visualizations: performance, predictions, and residuals
# ============================================================
# Figure 3.2B: mean R2 by model.
plt.figure(figsize=(7.0, 4.4))
plt.bar(baseline_summary['Model'], baseline_summary['Mean_R2'])
plt.ylabel('Mean holdout R²')
plt.xlabel('Baseline model')
plt.title('Baseline model comparison')
savefig('Fig3_2B_baseline_model_mean_R2.png')

# Figure 3.2C: model-by-target R2 heatmap.
heat = baseline_metrics.pivot_table(index='Parameter', columns='Model', values='R2').reindex(TARGET_NAMES)
plt.figure(figsize=(8.2, 6.2))
im = plt.imshow(heat.values, aspect='auto', vmin=-0.5, vmax=1.0, cmap='coolwarm')
plt.colorbar(im, label='R²')
plt.xticks(range(len(heat.columns)), heat.columns, rotation=30, ha='right')
plt.yticks(range(len(heat.index)), heat.index)
plt.title('Target-wise R² of baseline models')
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        v = heat.values[i, j]
        if np.isfinite(v):
            plt.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7)
savefig('Fig3_2C_baseline_model_target_heatmap.png')

# Figure 3.2D: measured-versus-predicted plot for the best baseline.
best_baseline_model = baseline_summary.iloc[0]['Model']
best_pred = classical_pred.get(best_baseline_model, None)
if best_baseline_model == '1D-CNN':
    best_pred = cnn_pred
elif best_baseline_model == 'LSTM':
    best_pred = lstm_pred

if best_pred is not None:
    plot_targets = [t for t in TARGET_NAMES if M_holdout[:, TARGET_NAMES.index(t)].sum() >= 3]
    ncols = 3
    nrows = int(np.ceil(len(plot_targets) / ncols))
    plt.figure(figsize=(ncols*4.0, nrows*3.7))
    for k, t in enumerate(plot_targets, 1):
        j = TARGET_NAMES.index(t)
        mask = M_holdout[:, j] > 0
        ax = plt.subplot(nrows, ncols, k)
        for s in SYSTEMS:
            mm = mask & (meta.iloc[holdout_idx]['System'].values == s)
            if mm.sum() > 0:
                ax.scatter(Y_holdout[mm, j], best_pred[mm, j], s=25, alpha=0.75, label=s)
        lo = np.nanmin([np.nanmin(Y_holdout[mask, j]), np.nanmin(best_pred[mask, j])])
        hi = np.nanmax([np.nanmax(Y_holdout[mask, j]), np.nanmax(best_pred[mask, j])])
        ax.plot([lo, hi], [lo, hi], '--', linewidth=1)
        ax.set_title(f'{t}\n{best_baseline_model}, R²={safe_r2(Y_holdout[mask,j], best_pred[mask,j]):.2f}')
        ax.set_xlabel('Measured')
        ax.set_ylabel('Predicted')
    savefig('Fig3_2D_best_baseline_prediction_scatter.png')

# Figure 3.2E: residual distribution.
res_rows = []
if best_pred is not None:
    for j, t in enumerate(TARGET_NAMES):
        mask = M_holdout[:, j] > 0
        for e in (best_pred[mask, j] - Y_holdout[mask, j]):
            res_rows.append({'Model': best_baseline_model, 'Parameter': t, 'Residual': float(e)})
res_df = pd.DataFrame(res_rows)
res_df.to_csv(TABLE_DIR / '3_2_best_baseline_residuals.csv', index=False, encoding='utf-8-sig')
if len(res_df):
    plt.figure(figsize=(8.0, 4.5))
    for t in res_df['Parameter'].unique()[:8]:
        vals = res_df.loc[res_df['Parameter'] == t, 'Residual'].values
        plt.hist(vals, bins=20, alpha=0.35, label=t)
    plt.axvline(0, linestyle='--', linewidth=1)
    plt.xlabel('Residual')
    plt.ylabel('Frequency')
    plt.title(f'Residual distribution of best baseline model: {best_baseline_model}')
    plt.legend(frameon=False, fontsize=8)
    savefig('Fig3_2E_best_baseline_residual_distribution.png')

