"""
TLE轨道预报精度分析 —— SGP4传播模块
封装sgp4库，提供轨道预报和坐标转换功能
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from typing import Optional, List, Tuple, Dict

from sgp4.api import Satrec, jday
from sgp4.earth_gravity import wgs84
from sgp4.conveniences import sat_epoch_datetime


def satrec_from_tle_row(row: pd.Series) -> Optional[Satrec]:
    """
    从数据行构建Satrec对象（支持CSV和TLE格式）
    """
    try:
        # 如果已有build方法（来自TLE文件解析）
        if "LINE1" in row.index and "LINE2" in row.index:
            sat = Satrec.twoline2rv(row["LINE1"], row["LINE2"])
        else:
            # 从CSV字段构建TLE字符串
            epoch_dt = row["EPOCH_DT"]
            if isinstance(epoch_dt, str):
                epoch_dt = pd.Timestamp(epoch_dt).to_pydatetime()
            elif isinstance(epoch_dt, pd.Timestamp):
                epoch_dt = epoch_dt.to_pydatetime()
            if epoch_dt.tzinfo is None:
                epoch_dt = epoch_dt.replace(tzinfo=timezone.utc)

            yr = epoch_dt.year % 100
            day = (epoch_dt.timetuple().tm_yday +
                   epoch_dt.hour / 24.0 +
                   epoch_dt.minute / 1440.0 +
                   epoch_dt.second / 86400.0)

            norad = int(row["NORAD_CAT_ID"])
            incl = float(row["INCLINATION"])
            raan = float(row["RA_OF_ASC_NODE"])
            ecc = float(row["ECCENTRICITY"])
            argp = float(row["ARG_OF_PERICENTER"])
            ma = float(row["MEAN_ANOMALY"])
            mm = float(row["MEAN_MOTION"])
            bstar = float(row.get("BSTAR", 0.0))
            ndot = float(row.get("MEAN_MOTION_DOT", 0.0))
            nddot = float(row.get("MEAN_MOTION_DDOT", 0.0))

            # 国际编号
            obj_id = row.get("OBJECT_ID", "00000A")
            intl_desig = (str(obj_id)[:8]).ljust(8) if isinstance(obj_id, str) else "00000A  "

            ecc_int = int(round(ecc * 1e7))
            ecc_str = f"{ecc_int:07d}"

            cat_full = f"{norad:05d}U"
            epoch_str = f"{yr:02d}{day:012.8f}"
            ndot_str = f"{ndot:+.8f}"

            # NDDOT
            if abs(nddot) < 1e-20:
                nddot_str = " 00000+0"
            else:
                ndsign = "-" if nddot < 0 else " "
                abs_nd = abs(nddot)
                nd_exp = int(np.floor(np.log10(abs_nd)))
                nd_mant = abs_nd / (10 ** nd_exp)
                nd_mant_str = f"{nd_mant:.5f}"[2:7]
                nddot_str = f"{ndsign}{nd_mant_str}-{abs(nd_exp)}" if nd_exp < 0 else f"{ndsign}{nd_mant_str}+{nd_exp}"

            # BSTAR
            if abs(bstar) < 1e-20:
                bstar_str = " 00000+0"
            else:
                bsign = "-" if bstar < 0 else " "
                abs_b = abs(bstar)
                exp = int(np.floor(np.log10(abs_b)))
                mant = abs_b / (10 ** exp)
                mant_str = f"{mant:.5f}"[2:7]
                bstar_str = f"{bsign}{mant_str}-{abs(exp)}" if exp < 0 else f"{bsign}{mant_str}+{exp}"

            line1 = (f"1 {cat_full} {intl_desig} {epoch_str} {ndot_str} {nddot_str} {bstar_str} 0  9992")
            line2 = (f"2 {norad:05d} {incl:8.4f} {raan:8.4f} {ecc_str}"
                     f" {argp:8.4f} {ma:8.4f} {mm:11.8f}12345")

            sat = Satrec.twoline2rv(line1, line2)
        return sat
    except Exception as e:
        return None


def propagate_to_epoch(sat: Satrec, target_dt: datetime) -> Optional[np.ndarray]:
    """
    将卫星轨道传播到指定历元
    返回 ECI 位置向量 [x, y, z] (km)
    """
    if sat is None:
        return None
    if target_dt.tzinfo is None:
        target_dt = target_dt.replace(tzinfo=timezone.utc)

    jd, jd_frac = jday(
        target_dt.year, target_dt.month, target_dt.day,
        target_dt.hour, target_dt.minute,
        target_dt.second + target_dt.microsecond / 1e6
    )
    error_code, r, v = sat.sgp4(jd, jd_frac)
    if error_code != 0:
        return None
    return np.array(r, dtype=float)


def propagate_with_delta(sat: Satrec, delta_days: float,
                         ref_dt: Optional[datetime] = None) -> Optional[np.ndarray]:
    """
    从参考历元向前传播delta_days天
    返回 ECI 位置向量 [x, y, z] (km)
    """
    if sat is None:
        return None
    if ref_dt is None:
        # 使用卫星历元
        ref_dt = sat_epoch_datetime(sat)
    if ref_dt.tzinfo is None:
        ref_dt = ref_dt.replace(tzinfo=timezone.utc)
    target_dt = ref_dt + timedelta(days=delta_days)
    return propagate_to_epoch(sat, target_dt)


def position_error(position1: np.ndarray, position2: np.ndarray) -> float:
    """
    计算两个位置向量的欧几里得距离（预报误差）
    """
    if position1 is None or position2 is None:
        return np.nan
    return float(np.linalg.norm(position1 - position2))


def compute_forecast_errors(sat: Satrec, epochs: List[datetime]) -> np.ndarray:
    """
    对同一卫星的连续TLE计算预报误差:
    对于每对连续的TLE (epoch_i, epoch_j), 从epoch_i传播到epoch_j,
    与epoch_j的真实位置比较
    """
    positions = []
    for epoch in epochs:
        pos = propagate_to_epoch(sat, epoch)
        positions.append(pos)

    errors = []
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            if positions[i] is not None and positions[j] is not None:
                dt_days = (epochs[j] - epochs[i]).total_seconds() / 86400.0
                err = position_error(positions[i], positions[j])
                errors.append((dt_days, err))
    return np.array(errors)


def eci_to_rtn(r_eci: np.ndarray, v_eci: np.ndarray) -> np.ndarray:
    """
    将ECI位置向量转换为RTN (径向-横向-法向) 坐标系
    返回 [R, T, N] 分量 (km)
    """
    r = np.linalg.norm(r_eci)
    v = np.linalg.norm(v_eci)

    # 径向 (R): 指向位置方向
    R_hat = r_eci / r

    # 法向 (N): 轨道角动量方向
    H = np.cross(r_eci, v_eci)
    N_hat = H / np.linalg.norm(H)

    # 横向 (T): R × N
    T_hat = np.cross(N_hat, R_hat)

    return np.array([R_hat, T_hat, N_hat])


def decompose_error_rtn(r_pred: np.ndarray, v_pred: np.ndarray,
                        r_true: np.ndarray, v_true: np.ndarray) -> Dict[str, float]:
    """
    将预报误差分解到RTN坐标系
    """
    R_hat, T_hat, N_hat = eci_to_rtn(r_true, v_true)
    delta_r = r_pred - r_true
    r_err = np.dot(delta_r, R_hat)
    t_err = np.dot(delta_r, T_hat)
    n_err = np.dot(delta_r, N_hat)
    total_err = np.linalg.norm(delta_r)

    return {
        "radial_km": r_err,
        "along_track_km": t_err,
        "cross_track_km": n_err,
        "total_km": total_err,
    }
