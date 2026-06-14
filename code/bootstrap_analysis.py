"""
TLE轨道预报精度分析 —— Bootstrap置信区间
支持百分位法、BCa法、Gaussian vs Bootstrap比较
"""

import numpy as np
from scipy import stats as scipy_stats
from typing import Dict, List, Tuple, Optional, Callable
import warnings


def bootstrap_mean(data: np.ndarray, n_resamples: int = 10000,
                   alpha: float = 0.05, random_state: int = 42) -> Dict:
    """
    均值的Bootstrap置信区间
    参数:
        data: 输入数据
        n_resamples: 重采样次数
        alpha: 显著性水平 (95% CI = 1-alpha)
    返回:
        {mean, ci_percentile, ci_bca, ci_gaussian, se_bootstrap, se_naive}
    """
    rng = np.random.default_rng(random_state)
    n = len(data)

    # 原始统计量
    orig_mean = np.mean(data)

    # Bootstrap重采样 (向量化，速度快10-100倍)
    samples = data[rng.integers(0, n, size=(n_resamples, n))]
    boot_means = np.mean(samples, axis=1)

    # Bootsrap标准误
    se_bootstrap = np.std(boot_means, ddof=1)

    # 百分位置信区间
    ci_percentile = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    # Gaussian置信区间
    se_naive = np.std(data, ddof=1) / np.sqrt(n)
    z = scipy_stats.norm.ppf(1 - alpha / 2)
    ci_gaussian = (orig_mean - z * se_naive, orig_mean + z * se_naive)

    # BCa置信区间
    ci_bca = _bca_ci(data, boot_means, np.mean, alpha, rng)

    # 比较区间宽度
    width_percentile = ci_percentile[1] - ci_percentile[0]
    width_bca = ci_bca[1] - ci_bca[0]
    width_gaussian = ci_gaussian[1] - ci_gaussian[0]

    return {
        "n": n,
        "mean": orig_mean,
        "se_bootstrap": se_bootstrap,
        "se_naive": se_naive,
        "ci_percentile": ci_percentile,
        "ci_bca": ci_bca,
        "ci_gaussian": ci_gaussian,
        "width_percentile": width_percentile,
        "width_bca": width_bca,
        "width_gaussian": width_gaussian,
        "boot_distribution": boot_means,
    }


def bootstrap_quantile(data: np.ndarray, q: float = 0.5,
                        n_resamples: int = 10000,
                        alpha: float = 0.05,
                        random_state: int = 42) -> Dict:
    """
    分位数的Bootstrap置信区间
    """
    rng = np.random.default_rng(random_state)
    n = len(data)
    orig_q = np.quantile(data, q)

    boot_qs = np.zeros(n_resamples)
    # 向量化重采样
    samples = data[rng.integers(0, n, size=(n_resamples, n))]
    boot_qs = np.quantile(samples, q, axis=1)

    ci_percentile = np.percentile(boot_qs, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return {
        "quantile": q,
        "value": orig_q,
        "ci_percentile": ci_percentile,
        "boot_distribution": boot_qs,
    }


def _bca_ci(data: np.ndarray, boot_stats: np.ndarray,
             statistic: Callable, alpha: float,
             rng: np.random.Generator) -> Tuple[float, float]:
    """
    BCa (Bias-corrected and accelerated) 置信区间
    """
    n = len(data)
    orig_stat = statistic(data)

    # Bias correction: z0
    prop_less = np.mean(boot_stats < orig_stat)
    z0 = scipy_stats.norm.ppf(prop_less)

    # Acceleration: a (使用jackknife, 向量化)
    if statistic == np.mean:
        # 解析计算jackknife: mean_{-i} = (sum - x_i) / (n-1)
        total = np.sum(data)
        jackknife_stats = (total - data) / (n - 1)
    else:
        jackknife_stats = np.zeros(n)
        for i in range(min(n, 5000)):  # 最多采样5000次减少计算量
            jack_sample = np.delete(data, i)
            jackknife_stats[i] = statistic(jack_sample)

    jack_mean = np.mean(jackknife_stats)
    num = np.sum((jack_mean - jackknife_stats)**3)
    den = 6 * np.sum((jack_mean - jackknife_stats)**2)**1.5
    a = num / den if den != 0 else 0

    # BCa区间端点
    z_alpha = scipy_stats.norm.ppf(alpha / 2)
    z_1minus = scipy_stats.norm.ppf(1 - alpha / 2)

    def bca_p(z):
        num = z0 + z
        den = 1 - a * (z0 + z)
        return scipy_stats.norm.cdf(z0 + num / den)

    p_low = bca_p(z_alpha)
    p_high = bca_p(z_1minus)

    # 处理边界情况
    p_low = np.clip(p_low, 0.001, 0.999)
    p_high = np.clip(p_high, 0.001, 0.999)

    return (np.percentile(boot_stats, p_low * 100),
            np.percentile(boot_stats, p_high * 100))


def bootstrap_regression(times: np.ndarray, errors: np.ndarray,
                          n_resamples: int = 5000,
                          alpha: float = 0.05,
                          random_state: int = 42) -> Dict:
    """
    Bootstrap回归：对误差增长模型参数的不确定性估计
    """
    from error_analysis import MODEL_FUNCTIONS, MODEL_INITIAL_GUESS, power_law_model
    from scipy.optimize import curve_fit

    rng = np.random.default_rng(random_state)
    n = len(times)

    # 原始拟合
    try:
        p0 = MODEL_INITIAL_GUESS["power"]
        popt_orig, _ = curve_fit(power_law_model, times, errors, p0=p0, maxfev=10000)
    except (RuntimeError, ValueError):
        return {"error": "原始拟合失败"}

    # Bootstrap重采样（残差bootstrap）
    residuals = errors - power_law_model(times, *popt_orig)
    residuals_centered = residuals - np.mean(residuals)

    boot_params = np.zeros((n_resamples, len(popt_orig)))
    boot_rmse = np.zeros(n_resamples)
    n_success = 0

    for i in range(n_resamples):
        boot_resid = rng.choice(residuals_centered, size=n, replace=True)
        boot_y = power_law_model(times, *popt_orig) + boot_resid
        try:
            popt_boot, _ = curve_fit(power_law_model, times, boot_y, p0=p0, maxfev=10000)
            boot_params[n_success] = popt_boot
            boot_rmse[n_success] = np.sqrt(np.mean((boot_y - power_law_model(times, *popt_boot))**2))
            n_success += 1
        except (RuntimeError, ValueError):
            continue

    if n_success < 100:
        return {"error": f"Bootstrap成功次数不足: {n_success}"}

    boot_params = boot_params[:n_success]
    boot_rmse = boot_rmse[:n_success]

    # 参数置信区间
    param_names = ["a (系数)", "b (指数)", "c (常数)"]
    param_ci = {}
    for j, name in enumerate(param_names):
        ci = np.percentile(boot_params[:, j], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        param_ci[name] = {
            "value": popt_orig[j],
            "ci_low": ci[0],
            "ci_high": ci[1],
            "boot_values": boot_params[:, j],
        }

    # 预报误差的Bootstrap CI
    horizons = np.array([1, 3, 7])
    pred_ci = {}
    for h in horizons:
        preds = boot_params[:, 0] * np.power(h, boot_params[:, 1]) + boot_params[:, 2]
        ci = np.percentile(preds, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        pred_ci[f"{h:.0f}d"] = {
            "horizon_days": h,
            "mean_pred": np.mean(preds),
            "ci_low": ci[0],
            "ci_high": ci[1],
            "boot_values": preds,
        }

    return {
        "n_resamples_success": n_success,
        "param_ci": param_ci,
        "prediction_ci": pred_ci,
        "boot_rmse_mean": np.mean(boot_rmse),
        "boot_params": boot_params,
    }


def bootstrap_orbit_comparison(data_by_type: Dict[str, np.ndarray],
                                horizon: float = 3,
                                n_resamples: int = 5000,
                                alpha: float = 0.05,
                                random_state: int = 42) -> Dict:
    """
    Bootstrap检验不同轨道类型的误差差异
    使用bootstrap-t方法检验均值差异
    """
    rng = np.random.default_rng(random_state)
    types = list(data_by_type.keys())
    results = {}

    for i in range(len(types)):
        for j in range(i + 1, len(types)):
            t1, t2 = types[i], types[j]

            # 筛选预报时段
            d1 = data_by_type[t1]
            d2 = data_by_type[t2]

            # bootstrap两样本检验
            def bs_test(d1, d2, n_resamples):
                n1, n2 = len(d1), len(d2)
                obs_diff = np.mean(d1) - np.mean(d2)

                boot_diffs = np.zeros(n_resamples)
                for k in range(n_resamples):
                    s1 = rng.choice(d1, size=n1, replace=True)
                    s2 = rng.choice(d2, size=n2, replace=True)
                    boot_diffs[k] = np.mean(s1) - np.mean(s2)

                se = np.std(boot_diffs, ddof=1)
                z = obs_diff / se if se > 0 else 0
                p_value = 2 * (1 - scipy_stats.norm.cdf(abs(z)))

                ci = np.percentile(boot_diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
                return {
                    "diff_mean": obs_diff,
                    "se": se,
                    "z_stat": z,
                    "p_value": p_value,
                    "ci_diff": ci,
                    "significant": p_value < alpha,
                }

            results[f"{t1}_vs_{t2}"] = bs_test(d1, d2, n_resamples)

    return results


def compare_gaussian_bootstrap(data: np.ndarray, alpha: float = 0.05) -> Dict:
    """
    比较Gaussian假设与Bootstrap置信区间
    """
    n = len(data)

    # Gaussian方法
    mean = np.mean(data)
    se = np.std(data, ddof=1) / np.sqrt(n)
    z = scipy_stats.norm.ppf(1 - alpha / 2)
    ci_gauss = (mean - z * se, mean + z * se)

    # Bootstrap方法
    bs_result = bootstrap_mean(data, n_resamples=10000, alpha=alpha)
    ci_perc = bs_result["ci_percentile"]
    ci_bca = bs_result["ci_bca"]

    # Kolmogorov-Smirnov正态检验
    ks_stat, ks_p = scipy_stats.kstest(data, 'norm', args=(np.mean(data), np.std(data, ddof=1)))

    # 正态性指标
    skewness = scipy_stats.skew(data)
    kurtosis = scipy_stats.kurtosis(data)
    shapiro_stat, shapiro_p = scipy_stats.shapiro(data[:min(2000, len(data))])

    return {
        "n": n,
        "mean": mean,
        "ci_gaussian": ci_gauss,
        "ci_percentile": ci_perc,
        "ci_bca": ci_bca,
        "gaussian_width": ci_gauss[1] - ci_gauss[0],
        "bootstrap_width": ci_perc[1] - ci_perc[0],
        "width_ratio": (ci_perc[1] - ci_perc[0]) / (ci_gauss[1] - ci_gauss[0]),
        "ks_stat": ks_stat,
        "ks_p_value": ks_p,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "shapiro_stat": shapiro_stat,
        "shapiro_p": shapiro_p,
        "is_normal": ks_p > alpha,
    }
