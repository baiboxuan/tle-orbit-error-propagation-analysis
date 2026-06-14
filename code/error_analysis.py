"""
TLE轨道预报精度分析 —— 误差分析与增长律拟合
"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy import stats as scipy_stats
from typing import Dict, List, Tuple, Optional, Callable


# ==================== 误差增长模型 ====================

def linear_model(t, a, b):
    """线性模型: a + b*t"""
    return a + b * t


def power_law_model(t, a, b, c):
    """幂律模型: a * t^b + c"""
    return a * np.power(t, b) + c


def quadratic_model(t, a, b, c):
    """二次模型: a*t^2 + b*t + c"""
    return a * t**2 + b * t + c


def exponential_model(t, a, b, c):
    """指数模型: a * exp(b*t) + c"""
    return a * np.exp(b * t) + c


MODEL_FUNCTIONS = {
    "linear": (linear_model, ["a (截距)", "b (斜率)"]),
    "power": (power_law_model, ["a (系数)", "b (指数)", "c (常数)"]),
    "quadratic": (quadratic_model, ["a (二次项)", "b (一次项)", "c (截距)"]),
    "exponential": (exponential_model, ["a (振幅)", "b (增长率)", "c (常数)"]),
}

MODEL_INITIAL_GUESS = {
    "linear": (0.0, 10.0),
    "power": (5.0, 0.8, 0.0),
    "quadratic": (0.5, 5.0, 0.0),
    "exponential": (1.0, 0.3, 0.0),
}

# 基准模型（用于比较）
BENCHMARK_MODEL = "power"


def fit_error_growth_model(times: np.ndarray, errors: np.ndarray,
                            model_name: str = "power") -> Optional[Dict]:
    """
    拟合单个误差增长模型
    参数:
        times: 时间数组（天）
        errors: 误差数组（km）
        model_name: 模型名称
    返回:
        {params, param_names, rmse, aic, bic, r_squared, pred_func}
    """
    func, param_names = MODEL_FUNCTIONS[model_name]
    p0 = MODEL_INITIAL_GUESS[model_name]

    # 去除NaN
    mask = ~(np.isnan(times) | np.isnan(errors))
    t, e = times[mask], errors[mask]
    if len(t) < len(p0) + 1:
        return None

    try:
        if model_name == "exponential":
            # 指数模型对初始值敏感，使用bounds
            popt, pcov = curve_fit(func, t, e, p0=p0,
                                   bounds=([-100, -2, -100], [100, 2, 100]),
                                   maxfev=10000)
        else:
            popt, pcov = curve_fit(func, t, e, p0=p0, maxfev=10000)
    except (RuntimeError, ValueError):
        return None

    # 计算拟合优度
    residuals = e - func(t, *popt)
    n = len(t)
    p = len(popt)
    rss = np.sum(residuals**2)
    rmse = np.sqrt(rss / n)
    tss = np.sum((e - np.mean(e))**2)
    r_squared = 1 - rss / tss if tss > 0 else 0
    aic = n * np.log(rss / n) + 2 * p
    bic = n * np.log(rss / n) + p * np.log(n)

    # 参数置信区间（95%）
    try:
        perr = np.sqrt(np.diag(pcov))
        ci_95 = 1.96 * perr
    except (ValueError, np.linalg.LinAlgError):
        ci_95 = np.full(p, np.nan)

    return {
        "model": model_name,
        "params": popt,
        "param_names": param_names,
        "param_ci": ci_95,
        "rmse": rmse,
        "r_squared": r_squared,
        "aic": aic,
        "bic": bic,
        "n": n,
        "residuals": residuals,
        "pred_func": lambda x: func(np.array(x, dtype=float), *popt),
    }


def fit_all_models(times: np.ndarray, errors: np.ndarray) -> Dict:
    """
    拟合所有候选模型并返回结果
    """
    results = {}
    for model_name in MODEL_FUNCTIONS:
        result = fit_error_growth_model(times, errors, model_name)
        if result is not None:
            results[model_name] = result
    return results


def select_best_model(results: Dict) -> Tuple[str, Dict]:
    """
    根据AIC选择最优模型
    """
    if not results:
        return None, None
    best_name = min(results, key=lambda k: results[k]["aic"])
    return best_name, results[best_name]


def compute_error_at_horizon(pred_func: Callable, horizons: List[float]) -> Dict:
    """
    使用拟合模型计算指定预报时长的误差
    """
    return {f"{h:.0f}d": float(pred_func(np.array([h]))[0]) for h in horizons}


# ==================== 轨道类型误差分析 ====================

def analyze_orbit_type_errors(orbit_errors: Dict[str, np.ndarray]) -> pd.DataFrame:
    """
    分析各轨道类型的误差统计
    orbit_errors: {orbit_type: [(dt_days, error_km), ...]}
    """
    rows = []
    for otype, err_arr in orbit_errors.items():
        if len(err_arr) == 0:
            continue
        times = err_arr[:, 0]
        errors = err_arr[:, 1]

        # 各预报时段的统计
        for horizon_day in [1, 3, 7]:
            mask = (times >= horizon_day - 0.5) & (times < horizon_day + 0.5)
            subset = errors[mask]
            if len(subset) == 0:
                continue
            rows.append({
                "orbit_type": otype,
                "horizon_days": horizon_day,
                "count": len(subset),
                "mean_km": np.mean(subset),
                "median_km": np.median(subset),
                "std_km": np.std(subset),
                "q25_km": np.percentile(subset, 25),
                "q75_km": np.percentile(subset, 75),
                "min_km": np.min(subset),
                "max_km": np.max(subset),
            })

        # 拟合增长模型
        model_result = fit_error_growth_model(times, errors, "power")
        if model_result:
            for horizon in [1, 3, 7]:
                pred_err = model_result["pred_func"](np.array([horizon]))[0]
                rows.append({
                    "orbit_type": otype,
                    "horizon_days": horizon,
                    "type": "fitted",
                    "fitted_error_km": pred_err,
                    "model_name": "power",
                    "r_squared": model_result["r_squared"],
                })

    return pd.DataFrame(rows)


# ==================== 误差增长曲线 ====================

def pooled_error_growth(data_by_type: Dict[str, np.ndarray]) -> Dict:
    """
    合并数据拟合各轨道类型的统一误差增长律
    """
    results = {}
    for otype, err_arr in data_by_type.items():
        if len(err_arr) == 0:
            continue
        times = err_arr[:, 0]
        errors = err_arr[:, 1]

        all_models = fit_all_models(times, errors)
        best_name, best_result = select_best_model(all_models)

        results[otype] = {
            "times": times,
            "errors": errors,
            "all_models": all_models,
            "best_model": best_name,
            "best_result": best_result,
            "horizon_predictions": compute_error_at_horizon(
                best_result["pred_func"], [1, 3, 7]
            ) if best_result else {},
        }
    return results
