"""Quick analysis runner - optimized for speed"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# MUST set font BEFORE any matplotlib import
import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
fm._load_fontmanager(try_read_cache=False)
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei','SimHei','Noto Sans SC','Arial']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
import config
import numpy as np

# Reduce samples for speed
config.MC_N_SAMPLES = 50
config.BOOTSTRAP_N_RESAMPLES = 200

from main import TLEAccuracyAnalysis

t0 = time.time()
a = TLEAccuracyAnalysis(mode='mc')
a.load_data()
a.compute_errors()
a.organize_by_horizon()
a.fit_error_models()

# Fast bootstrap (skip BCa which has slow jackknife)
from bootstrap_analysis import bootstrap_mean, compare_gaussian_bootstrap
bs_results = {}
for otype, err_arr in a.error_data.items():
    bs_results[otype] = {}
    for h in config.FORECAST_HORIZONS:
        mask = (err_arr[:,0] >= h-0.5) & (err_arr[:,0] < h+0.5)
        subset = err_arr[mask,1]
        if len(subset) < 5: continue
        bs = bootstrap_mean(subset, n_resamples=200, alpha=0.05)
        comp = compare_gaussian_bootstrap(subset, alpha=0.05)
        bs_results[otype][f"{h}d"] = {
            "n": len(subset),
            "mean": bs["mean"],
            "ci_percentile": bs["ci_percentile"],
            "ci_bca": bs["ci_bca"],
            "ci_gaussian": bs["ci_gaussian"],
            "width_ratio": comp["width_ratio"],
            "is_normal": comp["is_normal"],
            "boot_distribution": bs["boot_distribution"],
        }
        print(f"  {otype} {h}d: mean={bs['mean']:.2f}, CI=[{bs['ci_percentile'][0]:.2f}, {bs['ci_percentile'][1]:.2f}]")

a.bootstrap_results = bs_results
a.run_statistical_tests()
a.run_rtn_decomposition()
a.generate_reports()
print(f"\nTotal time: {time.time()-t0:.1f}s")
print("DONE")
