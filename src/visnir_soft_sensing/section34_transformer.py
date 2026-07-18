"""Generated from the supplied multisystem Vis-NIR analysis notebook.

This module is intended to support the English, GitHub-ready notebooks.
"""
from visnir_soft_sensing.section33_wgan import *  # noqa: F401,F403

import torch.nn as nn  # Ensure nn refers to torch.nn
# ============================================================
# 3.4.1 Enhanced system-aware Transformer architecture
# ============================================================
@dataclass
class ModelConfig:
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.20
    patch_size: int = 8
    batch_size: int = 64
    epochs: int = 12 if FAST_RUN else 160
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6 if FAST_RUN else 25
    use_system_embedding: bool = True
    use_coral: bool = True
    use_dynamic_task_weights: bool = True
    use_ema: bool = True
    use_stacking: bool = True
    use_wgan: bool = True
    coral_weight: float = 0.02
    ema_decay: float = 0.995
    n_ensemble: int = 2 if FAST_RUN else 5

class MultiScalePatchTransformer(nn.Module):
    def __init__(self, input_len, n_systems, n_targets, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        branch = cfg.d_model // 3
        # Allocate any remainder in d_model to the final convolution branch.
        branch_sizes = [branch, branch, cfg.d_model - 2 * branch]
        kernels = [3, 7, 15]
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(1, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.GELU())
            for ch, k in zip(branch_sizes, kernels)
        ])
        self.pool = nn.AvgPool1d(kernel_size=cfg.patch_size, stride=cfg.patch_size, ceil_mode=True)
        n_tokens = int(math.ceil(input_len / cfg.patch_size))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.pos = nn.Parameter(torch.randn(1, n_tokens + 1, cfg.d_model) * 0.02)
        self.sys_emb = nn.Embedding(n_systems + 1, cfg.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.n_heads, dim_feedforward=cfg.d_model*4,
            dropout=cfg.dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.d_model, 1))
            for _ in range(n_targets)
        ])

    def forward(self, x, s):
        z = x.unsqueeze(1)
        z = torch.cat([b(z) for b in self.branches], dim=1)  # [B, D, L]
        z = self.pool(z).transpose(1, 2)  # [B, T, D]
        cls = self.cls_token.expand(z.size(0), -1, -1)
        if self.cfg.use_system_embedding:
            cls = cls + self.sys_emb(s).unsqueeze(1)
        z = torch.cat([cls, z], dim=1)
        z = z + self.pos[:, :z.size(1), :]
        enc = self.encoder(z)
        feat = self.norm(enc[:, 0])
        out = torch.cat([head(feat) for head in self.heads], dim=1)
        return out, feat


def masked_huber_loss(pred, target, mask, task_weights=None, delta=1.0):
    """Masked Huber loss for multi-task regression with missing labels.

    Critical fix: missing target labels are represented by NaN. Directly evaluating
    Huber or MSE losses would propagate NaN even when multiplied by a zero mask.
    Missing targets are therefore replaced with safe values before masked reduction.
    """
    mask = mask.float()
    valid_count = mask.sum()
    if valid_count.item() <= 0:
        return pred.sum() * 0.0

    target_safe = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    loss = F.huber_loss(pred, target_safe, reduction='none', delta=delta)

    if task_weights is not None:
        task_weights = task_weights.to(loss.device).view(1, -1)
        loss = loss * task_weights

    loss = loss * mask
    return loss.sum() / valid_count.clamp_min(1.0)


def coral_loss(features, systems):
    """CORAL aligns covariance statistics across system-specific latent features."""
    unique = torch.unique(systems)
    if len(unique) < 2:
        return features.new_tensor(0.0)
    covs = []
    for s in unique:
        f = features[systems == s]
        if f.size(0) < 3:
            continue
        f = f - f.mean(dim=0, keepdim=True)
        cov = (f.t() @ f) / (f.size(0) - 1)
        covs.append(cov)
    if len(covs) < 2:
        return features.new_tensor(0.0)
    loss = 0.0
    n = 0
    for i in range(len(covs)):
        for j in range(i+1, len(covs)):
            loss = loss + torch.mean((covs[i] - covs[j]) ** 2)
            n += 1
    return loss / max(n, 1)


def init_ema_state(model):
    """Copy a model state_dict safely to CPU."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def clone_state_dict_from_state(state):
    """Create an independent copy of an existing state_dict."""
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def update_ema(ema_state, model, decay):
    """Implementation details and numerical safeguards.

    Implementation note.
    RuntimeError: result type Float can't be cast to Long
    """
    if ema_state is None:
        return
    with torch.no_grad():
        current = model.state_dict()
        for k, v in ema_state.items():
            cur = current[k].detach().cpu()
            if torch.is_floating_point(v):
                v.mul_(decay).add_(cur.to(dtype=v.dtype), alpha=1 - decay)
            else:
                v.copy_(cur)


def apply_ema(model, ema_state):
    """Load an EMA or best state into the model; retain current parameters when state is empty."""
    from collections.abc import Mapping
    if ema_state is None:
        print('[Warning] ema_state is None. Current model parameters will be used.')
        return model
    if not isinstance(ema_state, Mapping):
        raise TypeError(f'ema_state should be dict-like, but got {type(ema_state)}')
    model.load_state_dict(ema_state, strict=True)
    return model

# ============================================================
# 3.4.2 Transformer training, prediction, ensembling, and stacking
# ============================================================
def compute_task_weights(M, dynamic=True):
    if not dynamic:
        return torch.ones(M.shape[1], dtype=torch.float32, device=DEVICE)
    freq = np.maximum(M.sum(axis=0), 1.0)
    w = 1.0 / np.sqrt(freq)
    w = w / np.nanmean(w)
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def train_transformer_single(Xtr, Str, Ytr, Mtr, Xva, Sva, Yva, Mva, cfg: ModelConfig, seed=SEED):
    """Implementation details and numerical safeguards.

    Implementation note.
    Implementation note.
    Implementation note.
    Implementation note.
    Implementation note.
    """
    set_seed(seed)
    scaler_x = StandardScaler().fit(Xtr)
    Xtrz = scaler_x.transform(Xtr).astype(np.float32)
    Xvaz = scaler_x.transform(Xva).astype(np.float32)
    scaler_y = TargetScaler().fit(Ytr, Mtr)
    Ytrz = scaler_y.transform(Ytr)
    Yvaz = scaler_y.transform(Yva)

    model = MultiScalePatchTransformer(
        Xtr.shape[1], n_systems=len(SYSTEMS), n_targets=len(TARGET_NAMES), cfg=cfg
    ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))
    dl = DataLoader(SpectraDataset(Xtrz, Ytrz, Mtr, Str), batch_size=cfg.batch_size, shuffle=True)
    task_w = compute_task_weights(Mtr, cfg.use_dynamic_task_weights)

    best_loss = np.inf
    best_state = init_ema_state(model)
    patience_counter = 0
    ema_state = init_ema_state(model) if cfg.use_ema else None
    log = []

    val_x_tensor = torch.tensor(Xvaz, dtype=torch.float32, device=DEVICE)
    val_s_tensor = torch.tensor(Sva, dtype=torch.long, device=DEVICE)
    val_y_tensor = torch.tensor(Yvaz, dtype=torch.float32, device=DEVICE)
    val_m_tensor = torch.tensor(Mva, dtype=torch.float32, device=DEVICE)

    for ep in range(cfg.epochs):
        model.train()
        losses = []
        for xb, yb, mb, sb in dl:
            xb, yb, mb, sb = xb.to(DEVICE), yb.to(DEVICE), mb.to(DEVICE), sb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            pred, feat = model(xb, sb)
            loss = masked_huber_loss(pred, yb, mb, task_w)
            if cfg.use_coral:
                loss = loss + cfg.coral_weight * coral_loss(feat, sb)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if cfg.use_ema:
                update_ema(ema_state, model, cfg.ema_decay)
            losses.append(float(loss.detach().cpu()))
        scheduler.step()

        train_loss = float(np.nanmean(losses)) if len(losses) else np.inf

        model.eval()
        backup_state = None
        if cfg.use_ema:
            backup_state = init_ema_state(model)
            apply_ema(model, ema_state)
        with torch.no_grad():
            pred_va, _ = model(val_x_tensor, val_s_tensor)
            val_loss_tensor = masked_huber_loss(pred_va, val_y_tensor, val_m_tensor)
            val_loss = float(val_loss_tensor.detach().cpu()) if torch.isfinite(val_loss_tensor) else np.inf
        if cfg.use_ema and backup_state is not None:
            apply_ema(model, backup_state)

        log.append({'Epoch': ep + 1, 'TrainLoss': train_loss, 'ValLoss': val_loss})

        if np.isfinite(val_loss) and val_loss < best_loss:
            best_loss = val_loss
            if cfg.use_ema and ema_state is not None:
                best_state = clone_state_dict_from_state(ema_state)
            else:
                best_state = init_ema_state(model)
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= cfg.patience:
            break

    if best_state is None:
        print('[Warning] best_state is None. Fallback to final EMA/current state.')
        best_state = clone_state_dict_from_state(ema_state) if (cfg.use_ema and ema_state is not None) else init_ema_state(model)

    apply_ema(model, best_state)
    return model, scaler_x, scaler_y, pd.DataFrame(log)


def predict_transformer(model, scaler_x, scaler_y, X, S):
    Xz = scaler_x.transform(X).astype(np.float32)
    model.eval()
    with torch.no_grad():
        pred_z, feat = model(torch.tensor(Xz, dtype=torch.float32, device=DEVICE), torch.tensor(S, dtype=torch.long, device=DEVICE))
    pred = scaler_y.inverse_transform(pred_z.cpu().numpy())
    return pred, feat.cpu().numpy()


def ensemble_transformer_predict(models, scalers_x, scalers_y, X, S):
    preds = []
    feats = []
    for model, sx, sy in zip(models, scalers_x, scalers_y):
        p, f = predict_transformer(model, sx, sy, X, S)
        preds.append(p); feats.append(f)
    arr = np.stack(preds, axis=0)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0), arr, np.mean(np.stack(feats, axis=0), axis=0)


def fit_stacking_predictions(Xtr, Ytr, Mtr, Xva, Yva, Mva, Xte, tf_val_pred, tf_te_pred):
    """Fit a target-specific stacking calibrator using conventional-model and Transformer predictions."""
    final = tf_te_pred.copy()
    stack_rows = []
    classical_val, classical_te = [], []
    model_names = ['PLS', 'SVM', 'RF', 'BayesianRidge']
    for j, t in enumerate(TARGET_NAMES):
        mask_tr = Mtr[:, j] > 0
        mask_va = Mva[:, j] > 0
        if mask_tr.sum() < 10 or mask_va.sum() < 5:
            continue
        nlv = min(12 if FAST_RUN else 30, max(2, mask_tr.sum() // 5), Xtr.shape[1])
        models = [
            make_pipeline(StandardScaler(), PLSRegression(n_components=nlv)),
            make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.05, gamma='scale')),
            RandomForestRegressor(n_estimators=80 if FAST_RUN else 300, random_state=SEED, n_jobs=-1, min_samples_leaf=2),
            make_pipeline(StandardScaler(), BayesianRidge())
        ]
        val_cols = [tf_val_pred[mask_va, j]]
        te_cols = [tf_te_pred[:, j]]
        for mdl in models:
            try:
                mdl.fit(Xtr[mask_tr], Ytr[mask_tr, j])
                val_cols.append(np.asarray(mdl.predict(Xva[mask_va])).reshape(-1))
                te_cols.append(np.asarray(mdl.predict(Xte)).reshape(-1))
            except Exception:
                pass
        if len(val_cols) >= 2:
            X_meta_va = np.vstack(val_cols).T
            X_meta_te = np.vstack(te_cols).T
            meta_model = RidgeCV(alphas=[0.01, 0.1, 1, 10, 100]).fit(X_meta_va, Yva[mask_va, j])
            final[:, j] = meta_model.predict(X_meta_te)
            stack_rows.append({'Parameter': t, 'n_meta_features': X_meta_va.shape[1], 'Ridge_alpha': float(meta_model.alpha_)})
    return final, pd.DataFrame(stack_rows)

full_cfg = ModelConfig()
train_X_for_tf = X_train_aug if full_cfg.use_wgan else X_cal
train_S_for_tf = S_train_aug if full_cfg.use_wgan else S_cal
train_Y_for_tf = Y_train_aug if full_cfg.use_wgan else Y_cal
train_M_for_tf = M_train_aug if full_cfg.use_wgan else M_cal

models, scalers_x, scalers_y, logs = [], [], [], []
for k in range(full_cfg.n_ensemble):
    print(f'Training Transformer ensemble model {k+1}/{full_cfg.n_ensemble}')
    m, sx, sy, log = train_transformer_single(train_X_for_tf, train_S_for_tf, train_Y_for_tf, train_M_for_tf,
                                             X_val, S_val, Y_val, M_val, full_cfg, seed=SEED + k)
    log.insert(0, 'SeedIndex', k)
    models.append(m); scalers_x.append(sx); scalers_y.append(sy); logs.append(log)

transformer_log_df = pd.concat(logs, ignore_index=True)
transformer_log_df.to_csv(TABLE_DIR / '3_4_transformer_training_log.csv', index=False, encoding='utf-8-sig')

# Generate validation and holdout predictions.
tf_val_mean, tf_val_std, _, _ = ensemble_transformer_predict(models, scalers_x, scalers_y, X_val, S_val)
tf_hold_mean, tf_hold_std, tf_hold_all, hold_feat = ensemble_transformer_predict(models, scalers_x, scalers_y, X_holdout, S_holdout)

# Fit and apply stacking calibration.
final_hold_pred = tf_hold_mean
stack_meta_df = pd.DataFrame()
if full_cfg.use_stacking:
    final_hold_pred, stack_meta_df = fit_stacking_predictions(X_cal, Y_cal, M_cal, X_val, Y_val, M_val,
                                                             X_holdout, tf_val_mean, tf_hold_mean)
    stack_meta_df.to_csv(TABLE_DIR / '3_4_stacking_meta_info.csv', index=False, encoding='utf-8-sig')

transformer_metrics = metrics_by_target(Y_holdout, tf_hold_mean, M_holdout, 'Transformer_ensemble', 'Holdout')
final_metrics = metrics_by_target(Y_holdout, final_hold_pred, M_holdout, 'Transformer_plus_stacking', 'Holdout')
display(transformer_metrics)
display(final_metrics)
transformer_metrics.to_csv(TABLE_DIR / '3_4_transformer_metrics_by_target.csv', index=False, encoding='utf-8-sig')
final_metrics.to_csv(TABLE_DIR / '3_4_final_transformer_stacking_metrics_by_target.csv', index=False, encoding='utf-8-sig')

# ============================================================
# 3.4.3 Comparison of the Transformer and baseline models
# ============================================================
all_compare_metrics = pd.concat([baseline_metrics, transformer_metrics, final_metrics], ignore_index=True)
all_compare_summary = all_compare_metrics.groupby('Model').agg(
    Mean_R2=('R2','mean'), Mean_RMSE=('RMSE','mean'), Common_R2=('R2', lambda x: np.nan), n_targets=('Parameter','nunique')
).reset_index()
# Compute common- and system-specific target summaries separately.
rows = []
for model, g in all_compare_metrics.groupby('Model'):
    rows.append({
        'Model': model,
        'Mean_R2': float(g['R2'].mean()),
        'Common_R2': float(g[g['ParameterType']=='Common']['R2'].mean()),
        'Specific_R2': float(g[g['ParameterType']=='System-specific']['R2'].mean()),
        'Mean_RMSE': float(g['RMSE'].mean()),
        'Mean_MAE': float(g['MAE'].mean()),
        'n_targets': int(g['Parameter'].nunique())
    })
all_compare_summary = pd.DataFrame(rows).sort_values('Mean_R2', ascending=False)
display(all_compare_summary)
all_compare_summary.to_csv(TABLE_DIR / '3_4_all_model_comparison_summary.csv', index=False, encoding='utf-8-sig')
all_compare_metrics.to_csv(TABLE_DIR / '3_4_all_model_comparison_by_target.csv', index=False, encoding='utf-8-sig')

# Figure 3.4A: overall model comparison.
plt.figure(figsize=(8.0, 4.6))
x = np.arange(len(all_compare_summary))
plt.bar(x - 0.2, all_compare_summary['Common_R2'], width=0.4, label='Common parameters')
plt.bar(x + 0.2, all_compare_summary['Specific_R2'], width=0.4, label='System-specific parameters')
plt.xticks(x, all_compare_summary['Model'], rotation=35, ha='right')
plt.ylabel('Mean holdout R²')
plt.title('Model comparison on common and system-specific targets')
plt.legend(frameon=False)
savefig('Fig3_4A_model_comparison_common_specific_R2.png')

# Figure 3.4B: model-by-target performance heatmap.
heat = all_compare_metrics.pivot_table(index='Parameter', columns='Model', values='R2').reindex(TARGET_NAMES)
plt.figure(figsize=(10.5, 6.4))
im = plt.imshow(heat.values, aspect='auto', vmin=-0.5, vmax=1.0, cmap='coolwarm')
plt.colorbar(im, label='R²')
plt.xticks(range(len(heat.columns)), heat.columns, rotation=35, ha='right')
plt.yticks(range(len(heat.index)), heat.index)
plt.title('Target-wise R² across all compared models')
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        v = heat.values[i, j]
        if np.isfinite(v):
            plt.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7)
savefig('Fig3_4B_model_target_R2_heatmap.png')

# Figure 3.4C: measured-versus-predicted plot for the final model.
plot_targets = [t for t in TARGET_NAMES if M_holdout[:, TARGET_NAMES.index(t)].sum() >= 3]
ncols = 3
nrows = int(np.ceil(len(plot_targets) / ncols))
plt.figure(figsize=(ncols*4.2, nrows*3.9))
for k, t in enumerate(plot_targets, 1):
    j = TARGET_NAMES.index(t)
    mask = M_holdout[:, j] > 0
    ax = plt.subplot(nrows, ncols, k)
    for s in SYSTEMS:
        mm = mask & (meta.iloc[holdout_idx]['System'].values == s)
        if mm.sum() > 0:
            ax.scatter(Y_holdout[mm, j], final_hold_pred[mm, j], s=26, alpha=0.78, label=s)
    lo = np.nanmin([np.nanmin(Y_holdout[mask, j]), np.nanmin(final_hold_pred[mask, j])])
    hi = np.nanmax([np.nanmax(Y_holdout[mask, j]), np.nanmax(final_hold_pred[mask, j])])
    ax.plot([lo, hi], [lo, hi], '--', linewidth=1)
    ax.set_title(f'{t}\nR²={safe_r2(Y_holdout[mask,j], final_hold_pred[mask,j]):.2f}, RMSE={rmse(Y_holdout[mask,j], final_hold_pred[mask,j]):.2g}')
    ax.set_xlabel('Measured')
    ax.set_ylabel('Predicted')
savefig('Fig3_4C_final_transformer_prediction_scatter.png')

# Export predictions in long format.
prediction_rows = []
for ii, global_idx in enumerate(holdout_idx):
    for j, t in enumerate(TARGET_NAMES):
        if M_holdout[ii, j] > 0:
            prediction_rows.append({
                'SampleId': meta.iloc[global_idx]['SampleId'],
                'System': meta.iloc[global_idx]['System'],
                'Parameter': t,
                'Measured': float(Y_holdout[ii, j]),
                'TransformerPrediction': float(tf_hold_mean[ii, j]),
                'FinalPrediction': float(final_hold_pred[ii, j]),
                'EnsembleStd': float(tf_hold_std[ii, j]),
                'Residual': float(final_hold_pred[ii, j] - Y_holdout[ii, j])
            })
prediction_df = pd.DataFrame(prediction_rows)
display(prediction_df.head())
prediction_df.to_csv(TABLE_DIR / '3_4_final_prediction_long_table.csv', index=False, encoding='utf-8-sig')

# Figure 3.4D: residuals versus measured values.
plt.figure(figsize=(8.2, 4.8))
for t in plot_targets[:8]:
    sub = prediction_df[prediction_df['Parameter'] == t]
    plt.scatter(sub['Measured'], sub['Residual'], s=20, alpha=0.65, label=t)
plt.axhline(0, linestyle='--', linewidth=1)
plt.xlabel('Measured value')
plt.ylabel('Residual')
plt.title('Residual distribution of the final Transformer model')
plt.legend(frameon=False, fontsize=8, ncol=2)
savefig('Fig3_4D_final_model_residuals.png')

