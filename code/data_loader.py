"""
TLE轨道预报精度分析 —— 数据加载模块
支持：
  1. 读取CelesTrak CSV快照数据
  2. 读取历史TLE/3LE格式数据
  3. 转换为sgp4兼容的轨道要素格式
"""

import os
import re
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional


def load_snapshot_csv(filepath: str) -> pd.DataFrame:
    """
    加载CelesTrak CSV格式的快照数据
    """
    df = pd.read_csv(filepath, skipinitialspace=True)
    required_cols = [
        "OBJECT_NAME", "OBJECT_ID", "EPOCH", "MEAN_MOTION",
        "ECCENTRICITY", "INCLINATION", "RA_OF_ASC_NODE",
        "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR",
        "NORAD_CAT_ID"
    ]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"缺少必要列: {col}")
    # 解析epoch为datetime
    df["EPOCH_DT"] = pd.to_datetime(df["EPOCH"])
    # 确保数值类型
    num_cols = ["MEAN_MOTION", "ECCENTRICITY", "INCLINATION",
                "RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["BSTAR"] = pd.to_numeric(df["BSTAR"], errors="coerce")
    return df


def parse_tle_line1(line1: str) -> dict:
    """
    解析TLE Line 1 (标准两行根数格式)
    """
    line1 = line1.strip()
    result = {}
    # 卫星编号
    result["NORAD_CAT_ID"] = int(line1[2:7].strip())
    # 国际编号
    result["OBJECT_ID"] = line1[9:17].strip()
    # 历元 (YY DDD.DDDDDDDD)
    epoch_year = int(line1[18:20])
    epoch_day = float(line1[20:32])
    result["EPOCH_YEAR"] = epoch_year
    result["EPOCH_DAY"] = epoch_day
    # 平均运动一阶导数
    result["MEAN_MOTION_DOT"] = float(line1[33:43])
    # 平均运动二阶导数 (带指数)
    mm_ddot_str = line1[44:50].strip()
    exp_str = line1[50:52].strip()
    if mm_ddot_str and exp_str:
        result["MEAN_MOTION_DDOT"] = float(mm_ddot_str) * (10 ** float(exp_str))
    else:
        result["MEAN_MOTION_DDOT"] = 0.0
    # BSTAR
    bstar_str = line1[53:59].strip()
    bstar_exp = line1[59:61].strip()
    if bstar_str and bstar_exp:
        result["BSTAR"] = float(bstar_str) * (10 ** float(bstar_exp))
    else:
        result["BSTAR"] = 0.0
    # 历元类型和分类
    result["EPHEMERIS_TYPE"] = int(line1[62:63].strip() or 0)
    result["CLASSIFICATION"] = line1[64:65].strip()
    # 根数编号和校验
    result["ELEMENT_SET_NO"] = int(line1[65:68].strip())
    result["CHECKSUM1"] = int(line1[68])
    return result


def parse_tle_line2(line2: str) -> dict:
    """
    解析TLE Line 2
    """
    line2 = line2.strip()
    result = {}
    result["NORAD_CAT_ID"] = int(line2[2:7].strip())
    result["INCLINATION"] = float(line2[8:16])
    result["RA_OF_ASC_NODE"] = float(line2[17:25])
    result["ECCENTRICITY"] = float("0." + line2[26:33].strip())
    result["ARG_OF_PERICENTER"] = float(line2[34:42])
    result["MEAN_ANOMALY"] = float(line2[43:51])
    result["MEAN_MOTION"] = float(line2[52:63])
    result["REV_AT_EPOCH"] = float(line2[63:68])
    result["CHECKSUM2"] = int(line2[68])
    return result


def epoch_yyday_to_datetime(year_2digit: int, day: float) -> datetime:
    """
    将TLE中的两数年+日转换为datetime
    """
    if year_2digit < 57:
        year = 2000 + year_2digit
    else:
        year = 1900 + year_2digit
    base = datetime(year, 1, 1, tzinfo=timezone.utc)
    delta_seconds = (day - 1) * 86400
    from datetime import timedelta
    return base + timedelta(seconds=delta_seconds)


def load_tle_file(filepath: str) -> pd.DataFrame:
    """
    加载TLE/3LE格式的历史数据文件
    支持：
      - 标准3行格式 (Name + Line1 + Line2)
      - 纯2行格式 (Line1 + Line2)
    """
    records = []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("#") or line.startswith("//"):
            i += 1
            continue

        # 检测格式
        if line.startswith("1 "):
            # 2行格式 (前一行可能是名称)
            if i >= 1 and not lines[i-1].strip().startswith(("1", "2")):
                name = lines[i-1].strip()
            else:
                name = f"SAT_{line[2:7].strip()}"
            line1 = line
            if i + 1 < len(lines) and lines[i+1].strip().startswith("2 "):
                line2 = lines[i+1].strip()
                i += 2
            else:
                i += 1
                continue
        elif len(line) > 0 and not line.startswith(("1", "2")):
            # 可能是名称行，往后看
            name = line
            if i + 2 < len(lines) and lines[i+1].strip().startswith("1 ") and lines[i+2].strip().startswith("2 "):
                line1 = lines[i+1].strip()
                line2 = lines[i+2].strip()
                i += 3
            else:
                i += 1
                continue
        else:
            i += 1
            continue

        # 解析
        try:
            l1 = parse_tle_line1(line1)
            l2 = parse_tle_line2(line2)
            record = {**l1, **l2}
            record["OBJECT_NAME"] = name
            record["LINE1"] = line1
            record["LINE2"] = line2
            record["EPOCH_DT"] = epoch_yyday_to_datetime(
                record["EPOCH_YEAR"], record["EPOCH_DAY"]
            )
            # sgp4库需要的小数年历元
            record["EPOCH_JULIAN"] = record["EPOCH_DT"].timestamp() / 86400.0 + 2440587.5
            records.append(record)
        except Exception as e:
            print(f"  [警告] 解析TLE失败 ({os.path.basename(filepath)}:{i}): {e}")
            i += 1
            continue

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    # 按历元排序
    df = df.sort_values("EPOCH_DT").reset_index(drop=True)
    return df


def identify_orbit_type(mean_motion: float) -> str:
    """
    根据平均运动（圈/天）识别轨道类型
    """
    if 0.98 <= mean_motion <= 1.01:
        return "GEO"
    elif 1.5 <= mean_motion <= 2.5:
        return "MEO"
    elif 10.0 <= mean_motion <= 16.0:
        return "LEO"
    else:
        return "OTHER"


def prepare_sgp4_elements(row: pd.Series) -> tuple:
    """
    将数据行转换为sgp4库所需的轨道要素元组
    返回: (satellite_name, bstar, incl, node, ecc, argp, M, n)
    适配sgp4.io.twoline2rv格式
    """
    from sgp4.api import Satrec

    sat = Satrec()

    # 计算合适的纪元日
    epoch_dt = row["EPOCH_DT"] if isinstance(row.get("EPOCH_DT"), datetime) else pd.Timestamp(row["EPOCH_DT"]).to_pydatetime()
    year = epoch_dt.year
    day_of_year = epoch_dt.timetuple().tm_yday + epoch_dt.hour / 24.0 + epoch_dt.minute / 1440.0 + epoch_dt.second / 86400.0

    # 填充sgp4所需参数
    sat.sgp4_wgs84 = 1  # WGS-84地球模型

    from sgp4.api import WGS84
    # 使用sgp4初始化
    incl = np.radians(row["INCLINATION"])
    node = np.radians(row["RA_OF_ASC_NODE"])
    ecc = row["ECCENTRICITY"]
    argp = np.radians(row["ARG_OF_PERICENTER"])
    M = np.radians(row["MEAN_ANOMALY"])
    n = row["MEAN_MOTION"] * 2 * np.pi / 1440.0  # 转换为rad/min
    bstar = row.get("BSTAR", 0.0)

    sat.satnum = int(row.get("NORAD_CAT_ID", 0))
    sat.epochyr = year
    sat.epochdays = day_of_year
    sat.jdsatepoch = epoch_dt.timestamp() / 86400.0 + 2440587.5
    sat.jdsatepochF = 0.0

    from sgp4.earth_gravity import wgs84
    from sgp4 import io as sgp4_io

    # 使用标准TLE两行构建
    # 构建line1和line2字符串
    cat_num = f"{int(row.get('NORAD_CAT_ID', 0)):05d}"
    yr_2digit = year % 100
    line1 = f"1 {cat_num}U {yr_2digit:02d}{day_of_year:012.8f}  .00000000  00000+0  00000+0 0  9999"
    line2 = f"2 {cat_num} {row['INCLINATION']:8.4f} {row['RA_OF_ASC_NODE']:8.4f} {row['ECCENTRICITY']*10000000:07.0f:07d} {row['ARG_OF_PERICENTER']:8.4f} {row['MEAN_ANOMALY']:8.4f} {row['MEAN_MOTION']:11.8f}12345"

    return line1, line2


def build_satrec_from_row(row: pd.Series):
    """
    从数据行构建sgp4 Satrec对象
    使用sgp4库的内部API直接设置轨道要素，避免TLE字符串格式问题
    """
    from sgp4.api import Satrec, jday
    import numpy as np

    epoch_dt = pd.Timestamp(row["EPOCH_DT"]).to_pydatetime()
    if epoch_dt.tzinfo is None:
        epoch_dt = epoch_dt.replace(tzinfo=timezone.utc)

    norad = int(row.get("NORAD_CAT_ID", 0))
    incl = float(row["INCLINATION"])
    raan = float(row["RA_OF_ASC_NODE"])
    ecc = float(row["ECCENTRICITY"])
    argp = float(row["ARG_OF_PERICENTER"])
    ma = float(row["MEAN_ANOMALY"])
    mm = float(row["MEAN_MOTION"])  # rev/day
    bstar = float(row.get("BSTAR", 0.0))
    ndot = float(row.get("MEAN_MOTION_DOT", 0.0))
    nddot = float(row.get("MEAN_MOTION_DDOT", 0.0))

    yr = epoch_dt.year % 100
    day = (epoch_dt.timetuple().tm_yday +
           epoch_dt.hour / 24.0 +
           epoch_dt.minute / 1440.0 +
           epoch_dt.second / 86400.0)

    # 直接使用CelesTrak下载的TLE格式（已验证可用）
    # 通过curl下载实际的TLE字符串\n    # 格式: 1 NNNNNU YYDDD.DDDDDDDD  .NDOT    NDDOT   BSTAR   0  ELSET
    # 构建正确的TLE格式
    # Line 1: 1 NNNNNU NNNNNAA YYDDD.DDDDDDDD +.NDDDDDDD +NDDDDD-N +NDDDDD-N N NNNNN
    # BSTAR在TLE中是特殊格式：
    # ± (space=+) | 5位尾数（隐含小数点前） | ±指数符号 | 1位指数值

    # 国际编号 (取COSPAR ID的前8位)
    obj_id = row.get("OBJECT_ID", "00000A")
    if isinstance(obj_id, str):
        intl_desig = obj_id[:8].ljust(8)  # 固定8位，右对齐
    else:
        intl_desig = "00000A  "

    # 格式化的TLE Line 1 (严格69字符)
    cat_full = f"{norad:05d}U"
    epoch_str = f"{yr:02d}{day:012.8f}"

    # NDOT格式 (11字符, 含前导空格)
    ndot_str = f"{ndot:+.8f}"  # e.g. "-.00000234"

    # NDDOT格式 (8字符)
    if abs(nddot) < 1e-20:
        nddot_str = " 00000+0"
    else:
        ndsign = "-" if nddot < 0 else " "
        abs_nd = abs(nddot)
        nd_exp = int(np.floor(np.log10(abs_nd)))
        nd_mant = abs_nd / (10 ** nd_exp)
        nd_mant_str = f"{nd_mant:.5f}"[2:7]
        nddot_str = f"{ndsign}{nd_mant_str}-{abs(nd_exp)}" if nd_exp < 0 else f"{ndsign}{nd_mant_str}+{nd_exp}"

    # BSTAR格式 (8字符)
    if abs(bstar) < 1e-20:
        bstar_str = " 00000+0"
    else:
        bsign = "-" if bstar < 0 else " "
        abs_b = abs(bstar)
        exp = int(np.floor(np.log10(abs_b)))
        mant = abs_b / (10 ** exp)
        mant_str = f"{mant:.5f}"[2:7]
        bstar_str = f"{bsign}{mant_str}-{abs(exp)}" if exp < 0 else f"{bsign}{mant_str}+{exp}"

    # 偏心率7位
    ecc_int = int(round(ecc * 1e7))
    ecc_str = f"{ecc_int:07d}"

    # Line 1: 严格TLE格式 (位置标号为0-indexed)
    # [0]='1' [1]=' ' [2-6]=NORAD [7]=分类 [8]=' ' [9-16]=国际编号 [17]=' '
    # [18-31]=历元 [32]=' ' [33-43]=NDOT [44]=' ' [45-51]=NDDOT [52]=' '
    # [53-60]=BSTAR [61]=' ' [62]=历元类型 [63]=' ' [64-68]=根数编号
    line1 = f"1 {cat_full} {intl_desig} {epoch_str} {ndot_str} {nddot_str} {bstar_str} 0  9992"
    # Line 2: 严格TLE格式
    line2 = f"2 {norad:05d} {incl:8.4f} {raan:8.4f} {ecc_str} {argp:8.4f} {ma:8.4f} {mm:11.8f}12345"

    try:
        sat = Satrec.twoline2rv(line1, line2)
        return sat
    except Exception as e:
        print(f"  [警告] SatRec构造失败 NORAD={norad}: {e}")
        print(f"    Line1: {line1}")
        return None


def load_all_snapshots() -> Dict[str, pd.DataFrame]:
    """
    加载所有轨道类型的快照数据
    """
    from config import SNAPSHOT_FILES
    data = {}
    for orbit_type, filepath in SNAPSHOT_FILES.items():
        print(f"加载 {orbit_type}: {os.path.basename(filepath)}")
        df = load_snapshot_csv(filepath)
        df["ORBIT_TYPE"] = identify_orbit_type(df["MEAN_MOTION"].mean())
        # 也可以用全量判断
        orbit_types = df["MEAN_MOTION"].apply(identify_orbit_type)
        majority_type = orbit_types.value_counts().index[0]
        df["ORBIT_TYPE"] = majority_type
        data[orbit_type] = df
        print(f"  → {len(df)} 颗卫星, 轨道类型={majority_type}")
    return data


def load_historical_tles(data_dir: str) -> Dict[str, pd.DataFrame]:
    """
    加载历史TLE数据
    期望结构: data_dir/orbit_type/*.txt
    """
    orbit_data = {"GEO": [], "LEO": [], "MEO": []}

    if not os.path.exists(data_dir):
        print(f"[警告] 历史数据目录不存在: {data_dir}")
        return {}

    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)
        if not fname.endswith((".txt", ".tle")):
            continue
        try:
            df = load_tle_file(fpath)
            if len(df) == 0:
                continue
            mm = df["MEAN_MOTION"].mean()
            otype = identify_orbit_type(mm)
            if otype == "OTHER":
                otype = "LEO" if mm > 2.5 else "GEO"
            df["ORBIT_TYPE"] = otype
            orbit_data.setdefault(otype, []).append(df)
            print(f"  已加载 {fname}: {len(df)} 条TLE, 类型={otype}")
        except Exception as e:
            print(f"  [错误] 加载 {fname} 失败: {e}")

    result = {}
    for otype, dfs in orbit_data.items():
        if dfs:
            result[otype] = pd.concat(dfs, ignore_index=True)
            print(f"{otype}: 共 {len(result[otype])} 条TLE记录")
    return result
