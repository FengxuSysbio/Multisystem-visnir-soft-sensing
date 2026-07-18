"""Generated from the supplied multisystem Vis-NIR analysis notebook.

This module is intended to support the English, GitHub-ready notebooks.
"""
# ============================================================
# 0. Environment, dependencies, paths, and global parameters
# ============================================================
import os
import re
import json
import math
import time
import zipfile
import random
import warnings
from pathlib import Path
from dataclasses import dataclass, asdict, replace
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from scipy.signal import savgol_filter
from scipy.spatial.distance import cdist
from scipy.stats import skew, norm

from sklearn.model_selection import train_test_split, StratifiedShuffleSplit, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings('ignore')

# -------------------------
# User-configurable parameters
# -------------------------
FAST_RUN = os.getenv('VISNIR_FAST_RUN', 'true').strip().lower() in {'1', 'true', 'yes', 'y'}
SEED = int(os.getenv('VISNIR_SEED', '20260708'))

# Resolve the repository root from either the project root or the notebooks directory.
PROJECT_ROOT = Path(os.getenv('VISNIR_PROJECT_ROOT', Path.cwd())).expanduser().resolve()
if PROJECT_ROOT.name == 'notebooks':
    PROJECT_ROOT = PROJECT_ROOT.parent

DATA_PATH = Path(
    os.getenv('VISNIR_DATA_PATH', str(PROJECT_ROOT / 'data' / 'Data0708.xlsx'))
).expanduser().resolve()

OUT_DIR = Path(
    os.getenv('VISNIR_OUTPUT_DIR', str(PROJECT_ROOT / 'outputs'))
).expanduser().resolve()
FIG_DIR = OUT_DIR / 'figures'
TABLE_DIR = OUT_DIR / 'tables'
MODEL_DIR = OUT_DIR / 'models'
for d in [OUT_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SYSTEMS = ['Lin', 'GM', 'SLs', 'CAT']
SYSTEM_TO_ID = {s: i for i, s in enumerate(SYSTEMS)}
ID_TO_SYSTEM = {i: s for s, i in SYSTEM_TO_ID.items()}
UNKNOWN_SYSTEM_ID = len(SYSTEMS)  # Map an unseen LOSO system to the unknown embedding

TARGET_NAMES = [
    'RS_gL', 'TS_gL', 'NH4_mgL', 'Biomass', 'Glu_gL',
    'Lin_Titer_mgL', 'GM_Titer_gL', 'SLs_gL', 'CAT_UmL'
]
COMMON_TARGETS = ['RS_gL', 'TS_gL', 'NH4_mgL', 'Biomass', 'Glu_gL']
SPECIFIC_TARGETS = ['Lin_Titer_mgL', 'GM_Titer_gL', 'SLs_gL', 'CAT_UmL']

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', DEVICE)
print('Data path:', DATA_PATH.resolve())
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f'Dataset not found at {DATA_PATH}. Place Data0708.xlsx in the data directory '
        'or set the VISNIR_DATA_PATH environment variable.'
    )
print('Output directory:', OUT_DIR.resolve())

# -------------------------
# Random seeds and core metrics
# -------------------------
def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)
torch.set_num_threads(2)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def safe_r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 3 or np.nanstd(y_true[mask]) < 1e-12:
        return np.nan
    return float(r2_score(y_true[mask], y_pred[mask]))


def safe_mae(y_true, y_pred):
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return np.nan
    return float(mean_absolute_error(np.asarray(y_true)[mask], np.asarray(y_pred)[mask]))


def safe_mape(y_true, y_pred, eps=1e-8):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return np.nan
    denom = np.maximum(np.abs(y_true[mask]), eps)
    return float(np.mean(np.abs(y_pred[mask] - y_true[mask]) / denom) * 100)


def savefig(name, dpi=300):
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches='tight')
    print('Saved figure:', path)
    plt.show()
    return path

