"""Generated from the supplied multisystem Vis-NIR analysis notebook.

This module is intended to support the English, GitHub-ready notebooks.
"""
from visnir_soft_sensing.section32_baselines import *  # noqa: F401,F403

# ============================================================
# 3.3.1 Conditional WGAN-GP architecture and training functions
# ============================================================
class ConditionalGenerator(nn.Module):
    def __init__(self, noise_dim, n_systems, out_dim, hidden=256, emb_dim=16):
        super().__init__()
        self.emb = nn.Embedding(n_systems, emb_dim)
        self.net = nn.Sequential(
            nn.Linear(noise_dim + emb_dim, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, out_dim)
        )
    def forward(self, z, s):
        return self.net(torch.cat([z, self.emb(s)], dim=1))

class ConditionalCritic(nn.Module):
    def __init__(self, n_systems, in_dim, hidden=256, emb_dim=16):
        super().__init__()
        self.emb = nn.Embedding(n_systems, emb_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim + emb_dim, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1)
        )
    def forward(self, x, s):
        return self.net(torch.cat([x, self.emb(s)], dim=1)).view(-1)


def gradient_penalty(critic, real, fake, s, lambda_gp=10.0):
    alpha = torch.rand(real.size(0), 1, device=real.device)
    interp = alpha * real + (1 - alpha) * fake
    interp.requires_grad_(True)
    score = critic(interp, s)
    grad = torch.autograd.grad(
        outputs=score, inputs=interp,
        grad_outputs=torch.ones_like(score), create_graph=True, retain_graph=True, only_inputs=True
    )[0]
    gp = ((grad.norm(2, dim=1) - 1) ** 2).mean() * lambda_gp
    return gp


def train_wgan_gp(X_train, S_train, n_systems=len(SYSTEMS), ratio=6, seed=SEED):
    set_seed(seed)
    scaler = StandardScaler().fit(X_train)
    Xz = scaler.transform(X_train).astype(np.float32)
    dataset = torch.utils.data.TensorDataset(torch.tensor(Xz), torch.tensor(S_train, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    noise_dim = 64
    hidden = 128 if FAST_RUN else 256
    G = ConditionalGenerator(noise_dim, n_systems, X_train.shape[1], hidden=hidden).to(DEVICE)
    D = ConditionalCritic(n_systems, X_train.shape[1], hidden=hidden).to(DEVICE)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.9))
    n_critic = 3 if FAST_RUN else 5
    iterations = 80 if FAST_RUN else 30000

    log = []
    data_iter = iter(loader)
    for it in range(iterations):
        for _ in range(n_critic):
            try:
                real, sysb = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                real, sysb = next(data_iter)
            real, sysb = real.to(DEVICE), sysb.to(DEVICE)
            z = torch.randn(real.size(0), noise_dim, device=DEVICE)
            fake = G(z, sysb).detach()
            d_loss = D(fake, sysb).mean() - D(real, sysb).mean() + gradient_penalty(D, real, fake, sysb)
            opt_d.zero_grad(); d_loss.backward(); opt_d.step()
        z = torch.randn(real.size(0), noise_dim, device=DEVICE)
        fake = G(z, sysb)
        g_loss = -D(fake, sysb).mean()
        opt_g.zero_grad(); g_loss.backward(); opt_g.step()
        if it % max(1, iterations // 20) == 0 or it == iterations - 1:
            log.append({'Iteration': it, 'Generator_loss': float(g_loss.detach().cpu()), 'Critic_loss': float(d_loss.detach().cpu())})
    return G, scaler, pd.DataFrame(log), noise_dim


def generate_wgan_spectra(G, scaler, system_ids, n_samples, noise_dim=64, seed=SEED):
    set_seed(seed)
    G.eval()
    sys_tensor = torch.tensor(system_ids, dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        z = torch.randn(n_samples, noise_dim, device=DEVICE)
        Xz_fake = G(z, sys_tensor).cpu().numpy()
    X_fake = scaler.inverse_transform(Xz_fake).astype(np.float32)
    return X_fake

# Train the WGAN-GP and generate spectra at a 1:6 real-to-synthetic ratio per system.
WGAN_RATIO = 6
G_wgan, wgan_scaler, wgan_log, noise_dim = train_wgan_gp(X_cal, S_cal, ratio=WGAN_RATIO)
display(wgan_log.tail())
wgan_log.to_csv(TABLE_DIR / '3_3_wgan_gp_training_log.csv', index=False, encoding='utf-8-sig')

# Figure 3.3A: WGAN-GP training losses.
plt.figure(figsize=(7.4, 4.6))
plt.plot(wgan_log['Iteration'], wgan_log['Generator_loss'], label='Generator loss')
plt.plot(wgan_log['Iteration'], wgan_log['Critic_loss'], label='Critic loss')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('WGAN-GP training curves')
plt.legend(frameon=False)
savefig('Fig3_3A_wgan_gp_loss_curve.png')

# ============================================================
# 3.3.2 Augmentation-ratio screening, quality assessment, and pseudo-label assignment
# ============================================================
def cosine_similarity_mean(A, B):
    a = np.nanmean(A, axis=0)
    b = np.nanmean(B, axis=0)
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def peak_descriptor(X, waves):
    """Calculate the dominant peak position (lambda max) and FWHM."""
    rows = []
    for i in range(X.shape[0]):
        y = X[i]
        idx_max = int(np.nanargmax(y))
        y_min, y_max = np.nanmin(y), np.nanmax(y)
        half = y_min + 0.5 * (y_max - y_min)
        above = np.where(y >= half)[0]
        if len(above) >= 2:
            fwhm = float(waves[above[-1]] - waves[above[0]])
        else:
            fwhm = np.nan
        rows.append({'lambda_max': float(waves[idx_max]), 'FWHM': fwhm})
    return pd.DataFrame(rows)

# Screen real-to-synthetic ratios from 1:1 to 1:10.
ratio_rows = []
for ratio in range(1, 11):
    fake_list, fake_sys = [], []
    for s in SYSTEMS:
        sid = SYSTEM_TO_ID[s]
        n_real = int(np.sum(S_cal == sid))
        n_gen = max(1, n_real * ratio)
        Xf = generate_wgan_spectra(G_wgan, wgan_scaler, np.full(n_gen, sid), n_gen, noise_dim, seed=SEED + ratio + sid)
        fake_list.append(Xf); fake_sys.extend([sid] * n_gen)
    Xf_all = np.vstack(fake_list)
    sf_all = np.array(fake_sys)
    sim_all = cosine_similarity_mean(X_cal, Xf_all)
    ratio_rows.append({'Augmentation_ratio': f'1:{ratio}', 'ratio': ratio, 'Cosine_similarity_all': sim_all})
    for s in SYSTEMS:
        sid = SYSTEM_TO_ID[s]
        sim_s = cosine_similarity_mean(X_cal[S_cal == sid], Xf_all[sf_all == sid])
        ratio_rows.append({'Augmentation_ratio': f'1:{ratio}', 'ratio': ratio, 'System': s, 'Cosine_similarity': sim_s})
ratio_df = pd.DataFrame(ratio_rows)
display(ratio_df.head())
ratio_df.to_csv(TABLE_DIR / '3_3_wgan_ratio_cosine_similarity.csv', index=False, encoding='utf-8-sig')

plot_df = ratio_df[ratio_df['System'].notna()].copy() if 'System' in ratio_df.columns else pd.DataFrame()
plt.figure(figsize=(7.4, 4.8))
for s in SYSTEMS:
    sub = plot_df[plot_df['System'] == s]
    if len(sub):
        plt.plot(sub['ratio'], sub['Cosine_similarity'], marker='o', label=s)
plt.xlabel('Real:augmented ratio = 1:k')
plt.ylabel('Cosine similarity')
plt.title('WGAN-GP augmentation ratio selection')
plt.legend(frameon=False)
savefig('Fig3_3B_wgan_ratio_similarity.png')

# Generate the final augmented spectra.
X_fake_list, S_fake_list = [], []
for s in SYSTEMS:
    sid = SYSTEM_TO_ID[s]
    n_real = int(np.sum(S_cal == sid))
    n_gen = max(1, n_real * WGAN_RATIO)
    Xf = generate_wgan_spectra(G_wgan, wgan_scaler, np.full(n_gen, sid), n_gen, noise_dim, seed=SEED + 100 + sid)
    X_fake_list.append(Xf); S_fake_list.extend([sid] * n_gen)
X_fake = np.vstack(X_fake_list).astype(np.float32)
S_fake = np.array(S_fake_list, dtype=int)

# Assess real-versus-synthetic consistency using system-wise cosine similarity and peak descriptors.
sim_rows = []
for s in SYSTEMS:
    sid = SYSTEM_TO_ID[s]
    sim_rows.append({'System': s, 'Cosine_similarity_mean_spectrum': cosine_similarity_mean(X_cal[S_cal==sid], X_fake[S_fake==sid])})
sim_df = pd.DataFrame(sim_rows)
display(sim_df)
sim_df.to_csv(TABLE_DIR / '3_3_wgan_similarity_by_system.csv', index=False, encoding='utf-8-sig')

real_peak = peak_descriptor(X_cal, wavelengths); real_peak['Type'] = 'Real'
fake_peak = peak_descriptor(X_fake, wavelengths); fake_peak['Type'] = 'WGAN-GP'
peak_df = pd.concat([real_peak, fake_peak], ignore_index=True)
peak_df.to_csv(TABLE_DIR / '3_3_real_vs_wgan_peak_descriptors.csv', index=False, encoding='utf-8-sig')

# Assign pseudo-labels using within-system nearest neighbors.
Y_fake = np.full((len(X_fake), len(TARGET_NAMES)), np.nan, dtype=np.float32)
M_fake = np.zeros_like(Y_fake, dtype=np.float32)
for s in SYSTEMS:
    sid = SYSTEM_TO_ID[s]
    real_idx = np.where(S_cal == sid)[0]
    fake_idx = np.where(S_fake == sid)[0]
    nn = NearestNeighbors(n_neighbors=3).fit(X_cal[real_idx])
    dist, nei = nn.kneighbors(X_fake[fake_idx])
    for loc, neigh_local in zip(fake_idx, nei):
        neigh_global = real_idx[neigh_local]
        # Use the median reference value of nearest neighbors as the training-only pseudo-label.
        Y_fake[loc] = np.nanmedian(Y_cal[neigh_global], axis=0)
        M_fake[loc] = (np.nanmean(M_cal[neigh_global], axis=0) > 0.5).astype(np.float32)

# Assemble the augmented training set.
X_train_aug = np.vstack([X_cal, X_fake]).astype(np.float32)
S_train_aug = np.concatenate([S_cal, S_fake]).astype(int)
Y_train_aug = np.vstack([Y_cal, Y_fake]).astype(np.float32)
M_train_aug = np.vstack([M_cal, M_fake]).astype(np.float32)

print('Augmented training set:', X_train_aug.shape, Y_train_aug.shape)
np.save(TABLE_DIR / '3_3_X_fake_wgan.npy', X_fake)
pd.DataFrame(X_fake, columns=[str(w) for w in wavelengths]).assign(System=[ID_TO_SYSTEM[i] for i in S_fake]).to_csv(TABLE_DIR / '3_3_wgan_generated_spectra_matrix.csv', index=False, encoding='utf-8-sig')

# ============================================================
# 3.3.3 Synthetic-spectrum visualization: overlays, PCA/t-SNE, lambda-max, and FWHM
# ============================================================
# Figure 3.3C: real and generated spectral overlays.
plt.figure(figsize=(8.2, 5.2))
for s in SYSTEMS:
    sid = SYSTEM_TO_ID[s]
    mu_real = X_cal[S_cal == sid].mean(axis=0)
    mu_fake = X_fake[S_fake == sid].mean(axis=0)
    plt.plot(wavelengths, mu_real, linewidth=2.0, label=f'{s} real')
    plt.plot(wavelengths, mu_fake, linestyle='--', linewidth=2.0, label=f'{s} WGAN')
plt.xlabel('Wavelength')
plt.ylabel('Preprocessed spectral intensity')
plt.title('Real and WGAN-GP generated mean spectra')
plt.legend(frameon=False, ncol=2, fontsize=8)
savefig('Fig3_3C_real_vs_wgan_mean_spectra.png')

# Figure 3.3D: lambda-max and FWHM distributions.
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
for ax, col in zip(axes, ['lambda_max', 'FWHM']):
    data = [peak_df.loc[peak_df['Type'] == typ, col].dropna().values for typ in ['Real', 'WGAN-GP']]
    ax.boxplot(data, labels=['Real', 'WGAN-GP'])
    ax.set_title(col)
    ax.set_ylabel(col)
plt.suptitle('Peak descriptors of real and generated spectra')
savefig('Fig3_3D_peak_descriptor_boxplots.png')

# Figure 3.3E: overlap of real and generated spectra in PCA space.
X_mix = np.vstack([X_cal, X_fake])
type_mix = np.array(['Real'] * len(X_cal) + ['WGAN-GP'] * len(X_fake))
sys_mix = np.concatenate([S_cal, S_fake])
Z_mix = PCA(n_components=2, random_state=SEED).fit_transform(StandardScaler().fit_transform(X_mix))
embed_df = pd.DataFrame({
    'PC1': Z_mix[:, 0], 'PC2': Z_mix[:, 1], 'Type': type_mix, 'System': [ID_TO_SYSTEM[i] for i in sys_mix]
})
embed_df.to_csv(TABLE_DIR / '3_3_real_wgan_pca_scores.csv', index=False, encoding='utf-8-sig')
plt.figure(figsize=(7.0, 5.4))
for typ, marker in [('Real', 'o'), ('WGAN-GP', 'x')]:
    sub = embed_df[embed_df['Type'] == typ]
    plt.scatter(sub['PC1'], sub['PC2'], s=18, alpha=0.45, marker=marker, label=typ)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('PCA overlap between real and WGAN-GP spectra')
plt.legend(frameon=False)
savefig('Fig3_3E_real_wgan_pca_overlap.png')

# Optional t-SNE with subsampling for large augmented datasets.
max_tsne = 1200
if len(X_mix) > max_tsne:
    rng = np.random.default_rng(SEED)
    use = rng.choice(np.arange(len(X_mix)), size=max_tsne, replace=False)
else:
    use = np.arange(len(X_mix))
tsne = TSNE(n_components=2, random_state=SEED, init='pca', learning_rate='auto', perplexity=min(30, max(5, len(use)//30)))
Zt = tsne.fit_transform(StandardScaler().fit_transform(X_mix[use]))
tsne_plot_df = pd.DataFrame({'tSNE1': Zt[:,0], 'tSNE2': Zt[:,1], 'Type': type_mix[use]})
plt.figure(figsize=(7.0, 5.4))
for typ, marker in [('Real', 'o'), ('WGAN-GP', 'x')]:
    sub = tsne_plot_df[tsne_plot_df['Type'] == typ]
    plt.scatter(sub['tSNE1'], sub['tSNE2'], s=18, alpha=0.45, marker=marker, label=typ)
plt.xlabel('t-SNE 1')
plt.ylabel('t-SNE 2')
plt.title('t-SNE overlap between real and WGAN-GP spectra')
plt.legend(frameon=False)
savefig('Fig3_3F_real_wgan_tsne_overlap.png')

