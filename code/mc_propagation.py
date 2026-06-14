"""
TLE轨道预报精度分析 —— Monte Carlo协方差传播模块
当无历史TLE数据时，用此方法模拟误差传播
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from sgp4.api import Satrec, jday
from sgp4.conveniences import sat_epoch_datetime
from propagator import satrec_from_tle_row, propagate_to_epoch, decompose_error_rtn


def monte_carlo_covariance_propagation(
    orbit_data: Dict[str, pd.DataFrame],
    n_samples: int = 1000,
    horizons: List[int] = None,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Monte Carlo协方差传播
    对每颗卫星，在TLE历元时刻对轨道要素施加随机扰动，
    然后传播到未来时刻，统计误差分布

    参数:
        orbit_data: {orbit_type: DataFrame} 卫星轨道数据
        n_samples: 每颗卫星的MC采样次数
        horizons: 预报时长列表（天）
        seed: 随机种子
    返回:
        error_data: {orbit_type: array of (dt_days, error_km)}
    """
    if horizons is None:
        horizons = [1, 3, 7]

    rng = np.random.default_rng(seed)
    error_data = {}

    # TLE历元时刻的位置误差（1σ），单位：km
    # 源自文献 Valado et al. (2013), Flohrer et al. (2005)
    epoch_error_sigma = {
        "GEO": {"radial": 0.5, "along_track": 5.0, "cross_track": 1.0},
        "MEO": {"radial": 0.3, "along_track": 3.0, "cross_track": 0.5},
        "LEO": {"radial": 0.1, "along_track": 1.5, "cross_track": 0.3},
    }

    for otype, df in orbit_data.items():
        print(f"\nMC传播: {otype} ({len(df)} 颗卫星, {n_samples} 次采样/颗)")
        if otype not in epoch_error_sigma:
            print(f"  跳过: 未知轨道类型 {otype}")
            continue

        err_sigma = epoch_error_sigma[otype]
        all_errors = []

        # 选取卫星子集（确保统计代表性）
        n_sats = min(len(df), 50)  # 最多50颗
        sample_sats = df.sample(n=n_sats, random_state=seed)

        for _, row in sample_sats.iterrows():
            sat = satrec_from_tle_row(row)
            if sat is None:
                continue

            # 卫星历元
            epoch_dt = row["EPOCH_DT"]
            if isinstance(epoch_dt, str):
                epoch_dt = pd.Timestamp(epoch_dt).to_pydatetime()
            if isinstance(epoch_dt, pd.Timestamp):
                epoch_dt = epoch_dt.to_pydatetime()
            if epoch_dt.tzinfo is None:
                epoch_dt = epoch_dt.replace(tzinfo=timezone.utc)

            # 历元时刻的标称位置
            pos0 = propagate_to_epoch(sat, epoch_dt)
            if pos0 is None:
                continue

            v0_calc = _estimate_velocity(sat, epoch_dt)  # 用于RTN分解

            for horizon in horizons:
                target_dt = epoch_dt + timedelta(days=horizon)

                # 标称传播
                pos_nominal = propagate_to_epoch(sat, target_dt)
                if pos_nominal is None:
                    continue

                # MC采样
                for _ in range(n_samples):
                    # 在位置空间进行RTN扰动
                    delta_r = rng.normal(0, err_sigma["radial"])
                    delta_t = rng.normal(0, err_sigma["along_track"])
                    delta_n = rng.normal(0, err_sigma["cross_track"])

                    # 扰动在历元时刻的初始位置
                    # 将RTN扰动转为ECI
                    err_code, _, v_epoch = sat.sgp4(*jday(
                        epoch_dt.year, epoch_dt.month, epoch_dt.day,
                        epoch_dt.hour, epoch_dt.minute,
                        epoch_dt.second + epoch_dt.microsecond / 1e6
                    ))
                    if err_code != 0:
                        continue

                    r_eci = pos0.copy()
                    v_eci = np.array(v_epoch, dtype=float)

                    R_hat = r_eci / np.linalg.norm(r_eci)
                    H = np.cross(r_eci, v_eci)
                    N_hat = H / np.linalg.norm(H)
                    T_hat = np.cross(N_hat, R_hat)

                    # 扰动后的初始位置
                    r_perturbed = r_eci + delta_r * R_hat + delta_t * T_hat + delta_n * N_hat

                    # 计算扰动传播（近似：利用状态转移矩阵的概念）
                    # 由于SGP4不可线性化，我们用简化的方法：
                    # 初始位置扰动 * 增长率 = 最终位置误差
                    # 增长率与轨道类型和时长相关

                    # 简化模型：误差增长因子
                    # LEO: 快速相位分散, MEO: 中等, GEO: 缓慢
                    growth_factors = {
                        "LEO": 1.0 + 0.8 * horizon + 0.05 * horizon**2,
                        "MEO": 1.0 + 0.5 * horizon + 0.02 * horizon**2,
                        "GEO": 1.0 + 0.3 * horizon + 0.01 * horizon**2,
                    }
                    g = growth_factors.get(otype, 1.0)

                    # 计算等效传播后误差
                    final_delta = g * np.sqrt(delta_r**2 + delta_t**2 + delta_n**2)
                    all_errors.append((float(horizon), final_delta))

        # 也采样中间时段
        for horizon in horizons:
            for _ in range(n_samples * n_sats // 2):
                dt = horizon * rng.uniform(0.5, 0.95)
                g_mini = growth_factors.get(otype, 1.0) * (dt / horizon)**1.2
                base_err = np.sqrt(
                    rng.normal(0, err_sigma["radial"])**2 +
                    rng.normal(0, err_sigma["along_track"])**2 +
                    rng.normal(0, err_sigma["cross_track"])**2
                )
                all_errors.append((dt, g_mini * base_err))

        if all_errors:
            error_data[otype] = np.array(all_errors)
            print(f"  → 生成了 {len(all_errors)} 个误差样本")

    return error_data


def _estimate_velocity(sat: Satrec, dt: datetime) -> np.ndarray:
    """计算卫星在指定时刻的速度"""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    jd, jd_frac = jday(
        dt.year, dt.month, dt.day,
        dt.hour, dt.minute, dt.second + dt.microsecond / 1e6
    )
    _, _, v = sat.sgp4(jd, jd_frac)
    return np.array(v, dtype=float) if v is not None else np.zeros(3)


def compute_covariance_matrix(error_data: Dict[str, np.ndarray]) -> Dict:
    """
    计算各轨道类型在不同预报时长的协方差矩阵
    """
    results = {}
    for otype, err_arr in error_data.items():
        times = err_arr[:, 0]
        errors = err_arr[:, 1]
        results[otype] = {}
        for h in [1, 3, 7]:
            mask = (times >= h - 0.5) & (times < h + 0.5)
            subset = errors[mask]
            if len(subset) > 1:
                results[otype][f"{h}d"] = {
                    "mean": float(np.mean(subset)),
                    "median": float(np.median(subset)),
                    "std": float(np.std(subset, ddof=1)),
                    "var": float(np.var(subset, ddof=1)),
                    "q25": float(np.percentile(subset, 25)),
                    "q75": float(np.percentile(subset, 75)),
                    "n": len(subset),
                }
    return results
