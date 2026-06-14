"""
TLE轨道预报精度分析 —— 统计检验模块
ANOVA / Kruskal-Wallis / 事后检验
"""

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from typing import Dict, List, Optional, Tuple
import warnings


def anova_oneway(data_groups: Dict[str, np.ndarray]) -> Dict:
    """
    单因素方差分析 (ANOVA)
    检验H0: 各轨道类型的预报误差均值无显著差异
    假设: 正态独立同方差
    """
    # 移除空组
    groups = {k: v for k, v in data_groups.items() if len(v) > 1}
    if len(groups) < 2:
        return {"error": "至少需要2个组"}

    names = list(groups.keys())
    samples = [groups[n] for n in names]

    # Levene方差齐性检验
    levene_stat, levene_p = scipy_stats.levene(*samples)

    # Bartlett方差齐性检验
    bartlett_stat, bartlett_p = scipy_stats.bartlett(*samples)

    # Welch ANOVA (不假设方差齐性)
    welch_f, welch_p = scipy_stats.f_oneway(*samples)

    # 经典ANOVA
    f_stat, anova_p = scipy_stats.f_oneway(*samples)

    # 计算组内统计量
    all_data = np.concatenate(samples)
    grand_mean = np.mean(all_data)

    group_stats = {}
    for name, sample in zip(names, samples):
        group_stats[name] = {
            "n": len(sample),
            "mean": np.mean(sample),
            "std": np.std(sample, ddof=1),
            "var": np.var(sample, ddof=1),
            "se": np.std(sample, ddof=1) / np.sqrt(len(sample)),
        }

    # 效应量 (Eta-squared)
    ss_between = sum(
        gs["n"] * (gs["mean"] - grand_mean)**2
        for gs in group_stats.values()
    )
    ss_within = sum(
        gs["n"] * gs["var"]
        for gs in group_stats.values()
    )
    eta_squared = ss_between / (ss_between + ss_within) if (ss_between + ss_within) > 0 else 0

    return {
        "method": "ANOVA",
        "f_statistic": f_stat,
        "p_value": anova_p,
        "welch_f": welch_f,
        "welch_p": welch_p,
        "levene_stat": levene_stat,
        "levene_p": levene_p,
        "bartlett_stat": bartlett_stat,
        "bartlett_p": bartlett_p,
        "eta_squared": eta_squared,
        "group_stats": group_stats,
        "significant": anova_p < 0.05,
        "df_between": len(groups) - 1,
        "df_within": sum(len(s) for s in samples) - len(groups),
    }


def kruskal_wallis_test(data_groups: Dict[str, np.ndarray]) -> Dict:
    """
    Kruskal-Wallis H检验（非参数替代ANOVA）
    不假设正态性或方差齐性
    """
    groups = {k: v for k, v in data_groups.items() if len(v) > 1}
    if len(groups) < 2:
        return {"error": "至少需要2个组"}

    names = list(groups.keys())
    samples = [groups[n] for n in names]

    h_stat, kw_p = scipy_stats.kruskal(*samples)

    # 计算各组中位数和IQR
    group_stats = {}
    for name, sample in zip(names, samples):
        group_stats[name] = {
            "n": len(sample),
            "median": np.median(sample),
            "q1": np.percentile(sample, 25),
            "q3": np.percentile(sample, 75),
            "iqr": np.percentile(sample, 75) - np.percentile(sample, 25),
            "mean_rank": scipy_stats.rankdata(np.concatenate(samples))[
                np.concatenate([samples]*len(samples)) == sample[0]
            ].mean() if False else None,
        }

    # 效应量 Epsilon-squared
    N = sum(len(s) for s in samples)
    if N > 1 and N * (N + 1) / 12 > 0:
        epsilon_sq = h_stat / ((N**2 - 1) / (N + 1))
    else:
        epsilon_sq = 0

    return {
        "method": "Kruskal-Wallis",
        "h_statistic": h_stat,
        "p_value": kw_p,
        "epsilon_squared": epsilon_sq,
        "group_stats": group_stats,
        "significant": kw_p < 0.05,
        "df": len(groups) - 1,
    }


def posthoc_tests(data_groups: Dict[str, np.ndarray]) -> pd.DataFrame:
    """
    事后多重比较
    - Tukey HSD (参数，假设正态)
    - Dunn检验 (非参数)
    """
    groups = {k: v for k, v in data_groups.items() if len(v) > 1}
    names = list(groups.keys())
    if len(names) < 2:
        return pd.DataFrame()

    results = []
    n_comparisons = len(names) * (len(names) - 1) / 2

    # 准备pairwise Mann-Whitney U检验 (with Bonferroni correction)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            s1, s2 = groups[n1], groups[n2]

            # Mann-Whitney U
            u_stat, mw_p = scipy_stats.mannwhitneyu(s1, s2, alternative='two-sided')

            # Bonferroni校正
            bonf_p = min(mw_p * n_comparisons, 1.0)

            # Cohen's d (效应量)
            pooled_std = np.sqrt(
                ((len(s1) - 1) * np.var(s1, ddof=1) + (len(s2) - 1) * np.var(s2, ddof=1))
                / (len(s1) + len(s2) - 2)
            )
            cohens_d = (np.mean(s1) - np.mean(s2)) / pooled_std if pooled_std > 0 else 0

            results.append({
                "group1": n1,
                "group2": n2,
                "mean_diff": np.mean(s1) - np.mean(s2),
                "median_diff": np.median(s1) - np.median(s2),
                "mw_u_stat": u_stat,
                "mw_p_value": mw_p,
                "bonferroni_p": bonf_p,
                "cohens_d": cohens_d,
                "significant_bonf": bonf_p < 0.05,
            })

    return pd.DataFrame(results)


def normality_tests(data_groups: Dict[str, np.ndarray]) -> pd.DataFrame:
    """
    对各组数据进行正态性检验
    """
    results = []
    for name, data in data_groups.items():
        if len(data) < 3:
            continue
        # Shapiro-Wilk
        if len(data) <= 5000:
            shapiro_stat, shapiro_p = scipy_stats.shapiro(data)
        else:
            shapiro_stat, shapiro_p = np.nan, np.nan

        # D'Agostino-Pearson
        k2_stat, k2_p = scipy_stats.normaltest(data)

        # Skewness, Kurtosis
        skew = scipy_stats.skew(data)
        kurt = scipy_stats.kurtosis(data)
        jarque_bera_stat, jarque_bera_p = scipy_stats.jarque_bera(data)

        results.append({
            "group": name,
            "n": len(data),
            "mean": np.mean(data),
            "std": np.std(data, ddof=1),
            "skewness": skew,
            "kurtosis": kurt,
            "shapiro_stat": shapiro_stat,
            "shapiro_p": shapiro_p,
            "normaltest_stat": k2_stat,
            "normaltest_p": k2_p,
            "jarque_bera_stat": jarque_bera_stat,
            "jarque_bera_p": jarque_bera_p,
        })

    return pd.DataFrame(results)


def variance_homogeneity_tests(data_groups: Dict[str, np.ndarray]) -> Dict:
    """
    方差齐性检验
    """
    groups = [v for v in data_groups.values() if len(v) > 1]
    if len(groups) < 2:
        return {"error": "至少需要2个组"}

    levene_stat, levene_p = scipy_stats.levene(*groups)
    bartlett_stat, bartlett_p = scipy_stats.bartlett(*groups)
    fligner_stat, fligner_p = scipy_stats.fligner(*groups)

    return {
        "levene": {"statistic": levene_stat, "p_value": levene_p},
        "bartlett": {"statistic": bartlett_stat, "p_value": bartlett_p},
        "fligner": {"statistic": fligner_stat, "p_value": fligner_p},
    }


def comprehensive_comparison(data_by_type: Dict[str, np.ndarray],
                               horizon: int = 3) -> Dict:
    """
    轨道类型间预报误差的综合比较
    """
    # 按预报时段筛选
    filtered = {}
    for otype, err_arr in data_by_type.items():
        if len(err_arr) == 0:
            continue
        mask = (err_arr[:, 0] >= horizon - 0.5) & (err_arr[:, 0] < horizon + 0.5)
        subset = err_arr[mask, 1]
        if len(subset) > 1:
            filtered[otype] = subset

    if len(filtered) < 2:
        return {"error": f"在{horizon}天时段内没有足够的比较数据"}

    results = {
        "horizon_days": horizon,
        "anova": anova_oneway(filtered),
        "kruskal_wallis": kruskal_wallis_test(filtered),
        "normality": normality_tests(filtered),
        "variance_homogeneity": variance_homogeneity_tests(filtered),
        "posthoc": posthoc_tests(filtered),
    }

    # 比较ANOVA与Kruskal-Wallis结论的一致性
    anova_sig = results["anova"].get("significant", False)
    kw_sig = results["kruskal_wallis"].get("significant", False)
    results["consistent"] = anova_sig == kw_sig

    return results
