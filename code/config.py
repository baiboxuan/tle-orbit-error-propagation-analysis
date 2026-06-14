"""TLE轨道预报精度分析 —— 配置文件"""

# ==================== 路径配置 ====================
DATA_DIR = "C:/Users/xiepe/Desktop/新建文件夹(1)/新建文件夹/data"
OUTPUT_DIR = "C:/Users/xiepe/Desktop/新建文件夹(1)/新建文件夹/output"
FIGURE_DIR = f"{OUTPUT_DIR}/figures"

# 当前快照数据文件
SNAPSHOT_FILES = {
    "GEO": "C:/Users/xiepe/Desktop/新建文件夹(1)/新建文件夹/GEO：Active Geosynchronous.txt",
    "LEO": "C:/Users/xiepe/Desktop/新建文件夹(1)/新建文件夹/LEO：Starlink.txt",
    "MEO": "C:/Users/xiepe/Desktop/新建文件夹(1)/新建文件夹/MEO：Beidou.txt",
}

# 历史TLE数据目录（专业人士下载后放这里）
HISTORICAL_DIR = "C:/Users/xiepe/Desktop/新建文件夹(1)/新建文件夹/data/historical_tle"

# ==================== 分析参数 ====================
# 预报时间跨度（天）
FORECAST_HORIZONS = [1, 3, 7]

# Bootstrap参数
BOOTSTRAP_N_RESAMPLES = 10000  # 重采样次数
BOOTSTRAP_ALPHA = 0.05  # 置信水平（95% CI）
BCA_BIAS_CORRECTED = True  # 是否使用BCa校正

# 误差增长模型
ERROR_MODELS = ["linear", "power", "quadratic", "exponential"]

# Monte Carlo参数（当无历史数据时使用）
MC_N_SAMPLES = 10000
MC_SEED = 42

# ==================== 轨道分类 ====================
ORBIT_TYPES = {
    "GEO": "地球同步轨道 (Geosynchronous)",
    "LEO": "低地球轨道 (Low Earth Orbit)",
    "MEO": "中地球轨道 (Medium Earth Orbit)",
}

# 轨道分类阈值（平均运动，圈/天）
ORBIT_THRESHOLDS = {
    "GEO": (0.98, 1.01),     # 接近1圈/天
    "MEO": (1.5, 2.5),       # 约2圈/天（如北斗MEO ~1.86）
    "LEO": (10.0, 16.0),     # 约15圈/天
}

# ==================== SGP4误差模型参数 ====================
# 源自文献：TLE位置误差在历元时刻的典型值（1σ，单位：km）
# 参考资料：Flohrer et al. (2005), Vallado et al. (2013)
TLE_EPOCH_ERROR = {
    "GEO": {"radial": 0.5, "along_track": 5.0, "cross_track": 1.0, "total_3d": 5.5},
    "MEO": {"radial": 0.3, "along_track": 3.0, "cross_track": 0.5, "total_3d": 3.1},
    "LEO": {"radial": 0.1, "along_track": 1.5, "cross_track": 0.3, "total_3d": 1.5},
}

# ==================== 绘图设置 ====================
PLOT_STYLE = {
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.figsize": (10, 6),
}

COLORS = {
    "GEO": "#E74C3C",    # 红色
    "MEO": "#2ECC71",    # 绿色
    "LEO": "#3498DB",    # 蓝色
    "bootstrap": "#9B59B6",  # 紫色
    "gaussian": "#F39C12",   # 橙色
}
