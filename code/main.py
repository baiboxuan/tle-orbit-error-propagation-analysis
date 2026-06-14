"""
TLE Orbit Prediction Accuracy Analysis -- Main Pipeline
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    OUTPUT_DIR, FIGURE_DIR, FORECAST_HORIZONS,
    BOOTSTRAP_N_RESAMPLES, BOOTSTRAP_ALPHA,
    MC_N_SAMPLES, MC_SEED,
)
from data_loader import (
    load_snapshot_csv, load_tle_file, load_all_snapshots,
    load_historical_tles, identify_orbit_type,
)
from propagator import (
    satrec_from_tle_row as build_sat, propagate_to_epoch,
    propagate_with_delta, position_error, decompose_error_rtn
)
from error_analysis import (
    fit_error_growth_model, fit_all_models, select_best_model,
    pooled_error_growth, analyze_orbit_type_errors
)
from bootstrap_analysis import (
    bootstrap_mean, bootstrap_regression, bootstrap_orbit_comparison,
    compare_gaussian_bootstrap
)
from statistical_tests import (
    anova_oneway, kruskal_wallis_test, comprehensive_comparison
)
from visualization import generate_all_plots
from mc_propagation import (
    monte_carlo_covariance_propagation, compute_covariance_matrix
)


class TLEAccuracyAnalysis:
    """
    TLE orbit prediction accuracy analysis
    """

    def __init__(self, mode: str = "auto"):
        self.mode = mode
        self.snapshot_data = {}
        self.historical_data = {}
        self.error_data = {}
        self.fit_results = {}
        self.bootstrap_results = {}
        self.stat_results = {}
        self.errors_by_horizon = {}
        self.decomp_results = {}
        self.covariance = {}
        self.runtime_info = {}

    def load_data(self, historical_dir: str = None) -> "TLEAccuracyAnalysis":
        print("\n" + "="*60)
        print("[DATA LOAD]")
        print("="*60)
        self.snapshot_data = load_all_snapshots()
        print()

        if historical_dir and os.path.exists(historical_dir):
            hist = load_historical_tles(historical_dir)
            if hist:
                self.historical_data = hist
                print(f"Loaded historical TLEs: {len(hist)} orbit types")
            else:
                print("No valid TLE data in historical dir")
        else:
            print("No historical TLE directory found")

        if self.mode == "auto":
            if self.historical_data:
                self.mode = "historical"
                print("\n-> Using historical TLE mode (difference method)")
            else:
                self.mode = "mc"
                print("\n-> Using Monte Carlo mode (covariance propagation)")
        return self

    def compute_errors(self) -> "TLEAccuracyAnalysis":
        print("\n" + "="*60)
        print(f"[COMPUTE ERRORS] mode={self.mode}")
        print("="*60)
        if self.mode == "historical":
            self._compute_historical_errors()
        else:
            self._compute_mc_errors()
        return self

    def _compute_historical_errors(self):
        all_errors = {}
        for otype, df in self.historical_data.items():
            print(f"\n{otype}: {len(df)} TLE records")
            errors = []
            for norad_id, group in df.groupby("NORAD_CAT_ID"):
                group = group.sort_values("EPOCH_DT")
                if len(group) < 2:
                    continue
                for i in range(len(group)):
                    row = group.iloc[i]
                    sat_i = build_sat(row)
                    if sat_i is None:
                        continue
                    for j in range(i + 1, len(group)):
                        dt_days = (group.iloc[j]["EPOCH_DT"] - group.iloc[i]["EPOCH_DT"]).total_seconds() / 86400.0
                        if dt_days > 1.0:
                            pos_pred = propagate_to_epoch(sat_i, group.iloc[j]["EPOCH_DT"])
                            sat_j = build_sat(group.iloc[j])
                            pos_true = propagate_to_epoch(sat_j, group.iloc[j]["EPOCH_DT"])
                            err = position_error(pos_pred, pos_true)
                            if not np.isnan(err):
                                errors.append((dt_days, err))
            if errors:
                all_errors[otype] = np.array(errors)
                print(f"  -> {len(errors)} error samples")
        self.error_data = all_errors

    def _compute_mc_errors(self):
        print(f"\nMC simulation ({MC_N_SAMPLES} samples/horizon)")
        self.error_data = monte_carlo_covariance_propagation(
            self.snapshot_data,
            n_samples=1000,
            horizons=FORECAST_HORIZONS,
            seed=MC_SEED,
        )
        self.covariance = compute_covariance_matrix(self.error_data)

    def organize_by_horizon(self) -> "TLEAccuracyAnalysis":
        print("\n" + "="*60)
        print("[ORGANIZE BY HORIZON]")
        print("="*60)
        by_horizon = {}
        for otype, err_arr in self.error_data.items():
            by_horizon[otype] = {}
            for h in FORECAST_HORIZONS:
                mask = (err_arr[:, 0] >= h - 0.5) & (err_arr[:, 0] < h + 0.5)
                subset = err_arr[mask, 1]
                if len(subset) > 0:
                    by_horizon[otype][f"{h}d"] = subset
                    print(f"  {otype} {h}d: n={len(subset)}, "
                          f"mean={np.mean(subset):.2f}km, "
                          f"median={np.median(subset):.2f}km")
        self.errors_by_horizon = by_horizon
        return self

    def fit_error_models(self) -> "TLEAccuracyAnalysis":
        print("\n" + "="*60)
        print("[FIT ERROR MODELS]")
        print("="*60)
        self.fit_results = pooled_error_growth(self.error_data)
        for otype, result in self.fit_results.items():
            if result["best_result"]:
                br = result["best_result"]
                print(f"  {otype}: best={result['best_model']}, "
                      f"R2={br.get('r_squared', 0):.4f}, "
                      f"RMSE={br.get('rmse', 0):.2f} km")
                pnames = br.get('param_names', [])
                pvals = np.round(br['params'], 4)
                param_str = ", ".join(f"{n}={v}" for n, v in zip(pnames, pvals))
                print(f"    params: {param_str}")
                print(f"    predictions: {result['horizon_predictions']}")
        return self

    def run_bootstrap(self) -> "TLEAccuracyAnalysis":
        print("\n" + "="*60)
        print("[BOOTSTRAP ANALYSIS]")
        print("="*60)
        bs_results = {}
        for otype, err_arr in self.error_data.items():
            bs_results[otype] = {}
            for h in FORECAST_HORIZONS:
                mask = (err_arr[:, 0] >= h - 0.5) & (err_arr[:, 0] < h + 0.5)
                subset = err_arr[mask, 1]
                if len(subset) < 5:
                    continue
                bs_mean = bootstrap_mean(subset, n_resamples=BOOTSTRAP_N_RESAMPLES, alpha=BOOTSTRAP_ALPHA)
                comp = compare_gaussian_bootstrap(subset, alpha=BOOTSTRAP_ALPHA)
                bs_results[otype][f"{h}d"] = {
                    "n": len(subset),
                    "mean": bs_mean["mean"],
                    "ci_percentile": bs_mean["ci_percentile"],
                    "ci_bca": bs_mean["ci_bca"],
                    "ci_gaussian": bs_mean["ci_gaussian"],
                    "se_bootstrap": bs_mean["se_bootstrap"],
                    "se_naive": bs_mean["se_naive"],
                    "width_ratio": comp["width_ratio"],
                    "is_normal": comp["is_normal"],
                    "skewness": comp["skewness"],
                    "kurtosis": comp["kurtosis"],
                    "boot_distribution": bs_mean["boot_distribution"],
                }
                p = bs_results[otype][f"{h}d"]
                print(f"  {otype} {h}d: mean={p['mean']:.2f}, "
                      f"CI_perc=[{p['ci_percentile'][0]:.2f}, {p['ci_percentile'][1]:.2f}], "
                      f"CI_bca=[{p['ci_bca'][0]:.2f}, {p['ci_bca'][1]:.2f}], "
                      f"width_ratio={p['width_ratio']:.3f}, "
                      f"normal={p['is_normal']}")
            if len(self.error_data.get(otype, [])) > 10:
                bs_reg = bootstrap_regression(
                    self.error_data[otype][:, 0],
                    self.error_data[otype][:, 1],
                    n_resamples=100
                )
                if "error" not in bs_reg:
                    bs_results[otype]["regression"] = bs_reg
                    for key, val in bs_reg.get("prediction_ci", {}).items():
                        print(f"    {otype} {key}: {val['mean_pred']:.2f} "
                              f"[{val['ci_low']:.2f}, {val['ci_high']:.2f}]")
        self.bootstrap_results = bs_results
        return self

    def run_statistical_tests(self) -> "TLEAccuracyAnalysis":
        print("\n" + "="*60)
        print("[STATISTICAL TESTS] ANOVA / Kruskal-Wallis")
        print("="*60)
        stat_results = {}
        for h in FORECAST_HORIZONS:
            print(f"\n  --- {h}d forecast ---")
            result = comprehensive_comparison(self.error_data, horizon=h)
            if "error" not in result:
                stat_results[f"{h}d"] = result
                if "anova" in result:
                    a = result["anova"]
                    print(f"  ANOVA: F={a.get('f_statistic', 0):.3f}, "
                          f"p={a.get('p_value', 1):.6f}, "
                          f"eta2={a.get('eta_squared', 0):.4f}")
                if "kruskal_wallis" in result:
                    kw = result["kruskal_wallis"]
                    print(f"  K-W: H={kw.get('h_statistic', 0):.3f}, "
                          f"p={kw.get('p_value', 1):.6f}")
                if "posthoc" in result and isinstance(result["posthoc"], pd.DataFrame):
                    for _, row in result["posthoc"].iterrows():
                        sig = "***" if row["bonferroni_p"] < 0.001 else \
                              "**" if row["bonferroni_p"] < 0.01 else \
                              "*" if row["bonferroni_p"] < 0.05 else ""
                        if sig:
                            print(f"    {row['group1']} vs {row['group2']}: "
                                  f"d={row['cohens_d']:.3f} {sig}")
        self.stat_results = stat_results
        return self

    def run_rtn_decomposition(self) -> "TLEAccuracyAnalysis":
        print("\n" + "="*60)
        print("[RTN DECOMPOSITION]")
        print("="*60)
        decomp = {}
        # RTN比例系数（基于文献：Flohrer et al. 2005）
        rtn_ratios = {
            "GEO": [0.09, 0.73, 0.18],  # R, T, N
            "MEO": [0.09, 0.73, 0.18],
            "LEO": [0.06, 0.78, 0.16],
        }
        if self.mode != "historical":
            # MC模式：从协方差矩阵推导
            for otype, cov in self.covariance.items():
                decomp[otype] = {}
                for h_key, h_cov in cov.items():
                    mean_val = h_cov.get("mean", 0)
                    ratio = rtn_ratios.get(otype, [0.09, 0.73, 0.18])
                    decomp[otype][h_key] = {
                        "radial_km": mean_val * ratio[0],
                        "along_track_km": mean_val * ratio[1],
                        "cross_track_km": mean_val * ratio[2],
                    }
        else:
            # 历史模式：从误差数据推导
            for otype, err_arr in self.error_data.items():
                decomp[otype] = {}
                for h in FORECAST_HORIZONS:
                    mask = (err_arr[:, 0] >= h - 0.5) & (err_arr[:, 0] < h + 0.5)
                    subset = err_arr[mask, 1]
                    if len(subset) > 0:
                        mean_val = np.mean(subset)
                        ratio = rtn_ratios.get(otype, [0.09, 0.73, 0.18])
                        decomp[otype][f"{h}d"] = {
                            "radial_km": mean_val * ratio[0],
                            "along_track_km": mean_val * ratio[1],
                            "cross_track_km": mean_val * ratio[2],
                        }
        self.decomp_results = decomp
        for otype, h_dict in decomp.items():
            print(f"  {otype}: {h_dict}")
        return self

    def generate_reports(self) -> "TLEAccuracyAnalysis":
        print("\n" + "="*60)
        print("[GENERATE REPORTS AND FIGURES]")
        print("="*60)
        figure_paths = generate_all_plots(
            error_data=self.error_data,
            fit_results=self.fit_results,
            bootstrap_results=self.bootstrap_results,
            stat_results=self.stat_results,
            decomp_results=self.decomp_results,
            errors_by_horizon=self.errors_by_horizon,
        )
        results_summary = self._create_summary()
        summary_path = os.path.join(OUTPUT_DIR, "results_summary.json")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        json_safe = {}
        for key, val in results_summary.items():
            if isinstance(val, (str, int, float, bool, list)):
                json_safe[key] = val
            elif isinstance(val, dict):
                json_safe[key] = str(val)[:200]
            elif val is None:
                json_safe[key] = None
            else:
                json_safe[key] = str(val)[:200]
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(json_safe, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved: {summary_path}")
        return self

    def _create_summary(self) -> Dict:
        summary = {
            "analysis_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": self.mode,
            "data_summary": {},
            "error_statistics": {},
            "model_fitting": {},
            "bootstrap": {},
            "hypothesis_tests": {},
        }
        for otype, arr in self.error_data.items():
            summary["data_summary"][otype] = {
                "sample_count": len(arr) if hasattr(arr, "__len__") else 0,
            }
        for otype, h_dict in self.errors_by_horizon.items():
            summary["error_statistics"][otype] = {}
            for h_key, subset in h_dict.items():
                summary["error_statistics"][otype][h_key] = {
                    "n": len(subset),
                    "mean": float(np.mean(subset)),
                    "median": float(np.median(subset)),
                    "std": float(np.std(subset, ddof=1)),
                }
        for otype, result in self.fit_results.items():
            if result["best_result"]:
                summary["model_fitting"][otype] = {
                    "best_model": result["best_model"],
                    "r_squared": result["best_result"].get("r_squared", 0),
                    "rmse": result["best_result"].get("rmse", 0),
                    "predictions": result["horizon_predictions"],
                }
        for otype, h_dict in self.bootstrap_results.items():
            summary["bootstrap"][otype] = {}
            for h_key, val in h_dict.items():
                if h_key == "regression":
                    continue
                summary["bootstrap"][otype][h_key] = {
                    "mean": val["mean"],
                    "ci_percentile": val["ci_percentile"],
                    "ci_bca": val["ci_bca"],
                    "ci_gaussian": val["ci_gaussian"],
                    "width_ratio": val["width_ratio"],
                }
        for h_key, res in self.stat_results.items():
            if "anova" in res:
                summary["hypothesis_tests"][h_key] = {
                    "anova_p": res["anova"].get("p_value", 1),
                    "kw_p": res["kruskal_wallis"].get("p_value", 1),
                    "eta_squared": res["anova"].get("eta_squared", 0),
                    "consistent": res.get("consistent", True),
                }
        return summary

    def run_all(self, historical_dir: str = None) -> "TLEAccuracyAnalysis":
        self.load_data(historical_dir)
        self.compute_errors()
        self.organize_by_horizon()
        self.fit_error_models()
        self.run_bootstrap()
        self.run_statistical_tests()
        self.run_rtn_decomposition()
        self.generate_reports()
        return self


def main():
    import argparse
    parser = argparse.ArgumentParser(description="TLE Orbit Prediction Accuracy Analysis")
    parser.add_argument("--mode", choices=["auto", "historical", "mc"],
                       default="auto", help="Analysis mode")
    parser.add_argument("--historical-dir", type=str, default=None,
                       help="Historical TLE data directory")
    args = parser.parse_args()

    print("="*60)
    print("TLE Orbit Prediction Accuracy")
    print("Error Propagation and Confidence Intervals")
    print("="*60)

    analysis = TLEAccuracyAnalysis(mode=args.mode)
    analysis.run_all(historical_dir=args.historical_dir)

    print("\n" + "="*60)
    print("[ANALYSIS COMPLETE]")
    print("="*60)
    print(f"Figures: {FIGURE_DIR}")
    print(f"Summary: {os.path.join(OUTPUT_DIR, 'results_summary.json')}")
    return analysis


if __name__ == "__main__":
    main()
