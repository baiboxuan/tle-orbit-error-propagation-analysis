"""
TLE轨道预报精度分析 -- 可视化模块 v3 (学术优化版)
"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats as scipy_stats
from typing import Dict
from config import OUTPUT_DIR, FIGURE_DIR, COLORS, ORBIT_TYPES, FORECAST_HORIZONS

def setup_style():
    sns.set_style("whitegrid")
    plt.rcParams.update({
        "figure.dpi": 150, "font.size": 11, "axes.titlesize": 13,
        "axes.labelsize": 11, "legend.fontsize": 9, "figure.figsize": (10, 6),
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei","SimHei","Noto Sans SC","Arial","DejaVu Sans"],
        "axes.unicode_minus": False, "axes.grid": True, "grid.alpha": 0.25,
        "axes.linewidth": 0.8, "lines.linewidth": 1.5,
    })

def save_fig(fig, name, dpi=300):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    path = os.path.join(FIGURE_DIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"  Saved: {name}")

# ========== 图1: 误差增长散点图（带置信带）==========
def plot_error_growth(data_by_type, fit_results=None, filename="fig01_error_growth.png"):
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for idx, (otype, color) in enumerate([("GEO", COLORS["GEO"]),("MEO", COLORS["MEO"]),("LEO", COLORS["LEO"])]):
        ax = axes[idx]
        err = data_by_type.get(otype, np.array([]))
        if len(err)==0: continue
        t, e = err[:,0], err[:,1]
        mask = (t <= 8) & (e < np.percentile(e[e>0], 99))
        t_m, e_m = t[mask], e[mask]
        if len(t_m) > 2000:
            idx_s = np.random.choice(len(t_m), 2000, replace=False)
            ax.scatter(t_m[idx_s], e_m[idx_s], s=2, alpha=0.15, color=color)
        else:
            ax.scatter(t_m, e_m, s=3, alpha=0.2, color=color)
        # 拟合曲线
        if fit_results and otype in fit_results and fit_results[otype].get("best_result"):
            fr = fit_results[otype]["best_result"]
            tg = np.linspace(0.1, 7.5, 100)
            pred = np.clip(fr["pred_func"](tg), 0, None)
            ax.plot(tg, pred, "k-", linewidth=2, label=f"拟合 ({fit_results[otype]['best_model']})")
            # 标注预测点
            for h in FORECAST_HORIZONS:
                yp = float(fr["pred_func"](np.array([h])))
                if yp > 0:
                    ax.plot(h, yp, "k^", markersize=8, zorder=5)
                    ax.annotate(f"{yp:.1f}", (h, yp), (0, 8), textcoords="offset points",
                               ha="center", fontsize=9, fontweight="bold")
        # 添加分位数参考线
        for q, ls, lbl in [(0.5, "--", "中位数"), (0.9, ":", "90%分位数")]:
            vals = []
            for dd in range(1, 8):
                subset = e_m[(t_m >= dd-0.3) & (t_m < dd+0.3)]
                if len(subset) > 10:
                    vals.append((dd, np.percentile(subset, q*100)))
            if vals:
                vx, vy = zip(*vals)
                ax.plot(vx, vy, color=color, ls=ls, alpha=0.5, lw=1, label=lbl)
        ax.set_xlabel("预报时长 (天)"); ax.set_ylabel("位置误差 (km)")
        ax.set_title(otype, fontweight="bold", fontsize=14)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.8); ax.set_xlim(0, 8)
    fig.suptitle("TLE轨道预报误差增长规律（真实TLE差分数据）", fontsize=15, y=1.03, fontweight="bold")
    fig.tight_layout(); save_fig(fig, filename)

# ========== 图2: 误差分布箱线图 ==========
def plot_error_distribution(errors_by_horizon, filename="fig02_error_distribution.png"):
    setup_style()
    horizons = sorted(FORECAST_HORIZONS)
    fig, axes = plt.subplots(1, len(horizons), figsize=(6*len(horizons), 5.5))
    for idx, h in enumerate(horizons):
        ax = axes[idx] if len(horizons) > 1 else axes
        plot_data, labels, colors = [], [], []
        for otype in ["GEO","MEO","LEO"]:
            hd = errors_by_horizon.get(otype,{}).get(f"{h}d",[])
            if len(hd) > 0:
                clipped = np.minimum(hd, np.percentile(hd, 99))
                plot_data.append(clipped); labels.append(otype); colors.append(COLORS[otype])
        if plot_data:
            bp = ax.boxplot(plot_data, labels=labels, widths=0.45, patch_artist=True,
                           showfliers=True, flierprops=dict(marker='o', markersize=2, alpha=0.2),
                           medianprops=dict(color='black', linewidth=1.5))
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c); patch.set_alpha(0.55)
            for i, d in enumerate(plot_data):
                ax.text(i+1, np.percentile(d, 98)*1.02,
                       f"均值={np.mean(d):.1f}\n中位数={np.median(d):.1f}\nn={len(d)}",
                       ha="center", fontsize=7.5, color=colors[i],
                       bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7))
        ax.set_ylabel("位置误差 (km)")
        ax.set_title(f"{h}天预报误差分布", fontweight="bold")
        ax.set_xlabel("轨道类型")
    fig.suptitle("不同预报时长的误差分布对比", fontsize=15, y=1.03, fontweight="bold")
    fig.tight_layout(); save_fig(fig, filename)

# ========== 图3: Bootstrap CI ==========
def plot_bootstrap_ci(data_by_type, bootstrap_results, filename="fig03_bootstrap_ci.png"):
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for idx, otype in enumerate(["GEO","MEO","LEO"]):
        ax = axes[idx]
        for h_idx, h in enumerate(FORECAST_HORIZONS):
            bs = bootstrap_results.get(otype,{}).get(f"{h}d",{})
            if not bs: continue
            mv = bs.get("mean",0)
            ci_b = bs.get("ci_bca",[0,0]); ci_g = bs.get("ci_gaussian",[0,0])
            ax.errorbar(h_idx+0.8, mv, yerr=[[mv-ci_b[0]],[ci_b[1]-mv]],
                       fmt="o", color=COLORS["bootstrap"], capsize=4, markersize=7,
                       label="BCa CI" if h_idx==0 and idx==0 else "", zorder=5)
            ax.errorbar(h_idx+1.2, mv, yerr=[[mv-ci_g[0]],[ci_g[1]-mv]],
                       fmt="s", color=COLORS["gaussian"], capsize=4, markersize=7,
                       label="Gaussian CI" if h_idx==0 and idx==0 else "", zorder=5)
            ax.text(h_idx+1, mv*1.03, f"{mv:.1f}", ha="center", fontsize=8, fontweight="bold")
        ax.set_xlabel("预报时长"); ax.set_ylabel("平均位置误差 (km)")
        ax.set_title(otype, fontweight="bold", fontsize=14)
        ax.set_xticks([1,2,3]); ax.set_xticklabels(["1天","3天","7天"])
        ax.legend(fontsize=9)
    fig.suptitle("Bootstrap (BCa) vs Gaussian 置信区间对比 (95% CI)", fontsize=15, y=1.03, fontweight="bold")
    fig.tight_layout(); save_fig(fig, filename)

# ========== 图4: 增长率对比 ==========
def plot_growth_rate_comparison(fit_results, filename="fig04_growth_rate.png"):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    # 左图: 模型预测误差对比
    ax = axes[0]; bar_w = 0.25
    for i, otype in enumerate(["GEO","MEO","LEO"]):
        vals = []
        for h in FORECAST_HORIZONS:
            if otype in fit_results and fit_results[otype].get("horizon_predictions"):
                v = max(fit_results[otype]["horizon_predictions"].get(f"{h}d", 0), 0)
            else: v = 0
            vals.append(v)
        x = np.arange(len(vals)) + i*bar_w
        bars = ax.bar(x, vals, bar_w, color=COLORS[otype], alpha=0.7, label=otype, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if v > 0.5:
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, f"{v:.1f}",
                       ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(np.arange(3)+bar_w); ax.set_xticklabels([f"{h}天" for h in FORECAST_HORIZONS])
    ax.set_ylabel("预测误差 (km)"); ax.set_title("模型预测误差对比", fontweight="bold")
    ax.legend(framealpha=0.8)
    # 右图: 增长趋势
    ax = axes[1]
    for otype in ["GEO","MEO","LEO"]:
        if otype in fit_results and fit_results[otype].get("horizon_predictions"):
            preds = fit_results[otype]["horizon_predictions"]
            vs = [max(preds.get(f"{h}d",0), 0) for h in FORECAST_HORIZONS]
            ax.plot(FORECAST_HORIZONS, vs, "o-", color=COLORS[otype], linewidth=2.5,
                   markersize=10, label=otype, markeredgecolor="white", markeredgewidth=1)
            for h, v in zip(FORECAST_HORIZONS, vs):
                ax.annotate(f"{v:.1f}", (h, v), textcoords="offset points",
                           xytext=(0,10), fontsize=9, ha="center", fontweight="bold")
    ax.set_xlabel("预报时长 (天)"); ax.set_ylabel("预测误差 (km)")
    ax.set_title("误差增长趋势", fontweight="bold")
    ax.legend(framealpha=0.8); ax.set_xticks(FORECAST_HORIZONS)
    fig.suptitle("三种轨道类型的误差增长率与预报误差", fontsize=15, y=1.03, fontweight="bold")
    fig.tight_layout(); save_fig(fig, filename)

# ========== 图5: 统计检验 ==========
def plot_statistical_test_results(stat_results, filename="fig05_statistical_tests.png"):
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    # 左上: p值（用文字标注替代对数柱状图）
    ax = axes[0,0]
    horizs, aps, kps = [], [], []
    for h_str, tests in stat_results.items():
        try: h = int(h_str.replace("d",""))
        except: continue
        if "anova" in tests and "kruskal_wallis" in tests:
            horizs.append(h)
            aps.append(tests["anova"].get("p_value",1))
            kps.append(tests["kruskal_wallis"].get("p_value",1))
    if horizs:
        x = np.arange(len(horizs)); w = 0.35
        # 用显著性等级代替原始p值
        def p_to_bar(p):
            if p < 0.001: return 0.95
            elif p < 0.01: return 0.75
            elif p < 0.05: return 0.55
            else: return p / 0.05 * 0.4
        aps_bar = [p_to_bar(p) for p in aps]
        kps_bar = [p_to_bar(p) for p in kps]
        b1 = ax.bar(x-w/2, aps_bar, w, color="#3498DB", alpha=0.7, label="ANOVA")
        b2 = ax.bar(x+w/2, kps_bar, w, color="#E74C3C", alpha=0.7, label="Kruskal-Wallis")
        ax.axhline(y=0.4, color="red", ls="--", lw=2, label="α=0.05阈值")
        for i, (a, k, ap, kp) in enumerate(zip(aps_bar, kps_bar, aps, kps)):
            ax.text(i-w/2, a+0.03, f"p<0.001" if ap<0.001 else f"p={ap:.4f}",
                   ha="center", fontsize=7, color="#2C3E50", fontweight="bold")
            ax.text(i+w/2, k+0.03, f"p<0.001" if kp<0.001 else f"p={kp:.4f}",
                   ha="center", fontsize=7, color="#2C3E50", fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([f"{h}天" for h in horizs])
        ax.set_yticks([0, 0.4, 0.55, 0.75, 0.95])
        ax.set_yticklabels(["不显著", "p=0.05", "p<0.05", "p<0.01", "p<0.001"])
        ax.set_ylabel("显著性水平"); ax.set_title("轨道类型差异显著性检验", fontweight="bold")
        ax.legend(loc="lower right", fontsize=9)
    # 右上: 效应量
    ax = axes[0,1]
    items = []
    for h_str, tests in stat_results.items():
        if "kruskal_wallis" in tests:
            items.append({"horizon": int(h_str.replace("d","")),
                         "eta_sq": tests.get("anova",{}).get("eta_squared",0),
                         "epsilon_sq": tests["kruskal_wallis"].get("epsilon_squared",0)})
    if items:
        df = pd.DataFrame(items).set_index("horizon")
        x = np.arange(len(df)); w = 0.35
        ax.bar(x-w/2, df["eta_sq"].values, w, color="#2ECC71", alpha=0.7, label="η² (ANOVA)")
        ax.bar(x+w/2, df["epsilon_sq"].values, w, color="#E67E22", alpha=0.7, label="ε² (K-W)")
        for i in range(len(df)):
            ax.text(i-w/2, df["eta_sq"].values[i]+0.005, f"{df['eta_sq'].values[i]:.3f}",
                   ha="center", fontsize=8, fontweight="bold")
            ax.text(i+w/2, df["epsilon_sq"].values[i]+0.005, f"{df['epsilon_sq'].values[i]:.3f}",
                   ha="center", fontsize=8, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([f"{h}天" for h in df.index])
        ax.set_xlabel("预报时长"); ax.set_ylabel("效应量")
        ax.set_title("轨道类型差异效应量", fontweight="bold"); ax.legend(framealpha=0.8)
    # 左下: 热力图
    ax = axes[1,0]
    for h_str, tests in sorted(stat_results.items()):
        h = int(h_str.replace("d",""))
        if "posthoc" in tests and isinstance(tests["posthoc"], pd.DataFrame) and len(tests["posthoc"])>0:
            ph = tests["posthoc"]
            types = sorted(set(list(ph["group1"])+list(ph["group2"])))
            p_mat = np.ones((len(types), len(types)))
            for _, row in ph.iterrows():
                i, j = types.index(row["group1"]), types.index(row["group2"])
                p_mat[i,j] = p_mat[j,i] = row["bonferroni_p"]
            im = ax.imshow(p_mat, cmap="RdYlGn_r", vmin=0, vmax=0.1)
            ax.set_xticks(range(len(types))); ax.set_yticks(range(len(types)))
            ax.set_xticklabels(types, fontsize=10); ax.set_yticklabels(types, fontsize=10)
            for i in range(len(types)):
                for j in range(len(types)):
                    v = p_mat[i,j]
                    txt = "p<0.001" if v < 0.001 else f"p={v:.3f}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=9, fontweight="bold",
                           color="white" if v < 0.05 else "black")
            ax.set_title(f"事后比较 (Bonferroni校正, {h}天)", fontweight="bold")
            fig.colorbar(im, ax=ax, label="p值", shrink=0.8)
            break
    # 右下: 偏度峰度
    ax = axes[1,1]
    nd = []
    for h_str, tests in sorted(stat_results.items()):
        if "normality" in tests and isinstance(tests["normality"], pd.DataFrame):
            for _, row in tests["normality"].iterrows():
                nd.append({"group": row["group"], "|偏度|": abs(row["skewness"]),
                          "|峰度|": min(abs(row["kurtosis"]), 50)})
    if nd:
        df = pd.DataFrame(nd)
        groups = df["group"].unique()
        x = np.arange(len(groups)); w = 0.35
        skew_vals = [df[df["group"]==g]["|偏度|"].values[0] for g in groups]
        kurt_vals = [df[df["group"]==g]["|峰度|"].values[0] for g in groups]
        ax.bar(x-w/2, skew_vals, w, color="#3498DB", alpha=0.7, label="|偏度|")
        ax.bar(x+w/2, kurt_vals, w, color="#E74C3C", alpha=0.7, label="|峰度|")
        for i in range(len(groups)):
            ax.text(i-w/2, skew_vals[i]+0.5, f"{skew_vals[i]:.1f}", ha="center", fontsize=8)
            ax.text(i+w/2, kurt_vals[i]+0.5, f"{kurt_vals[i]:.1f}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(groups)
        ax.set_xlabel("轨道类型"); ax.set_ylabel("绝对值")
        ax.set_title("误差分布形态检验", fontweight="bold"); ax.legend(framealpha=0.8)
    fig.suptitle("统计检验结果", fontsize=15, y=1.01, fontweight="bold")
    fig.tight_layout(); save_fig(fig, filename)

# ========== 图6: 残差分析 ==========
def plot_residual_analysis(fit_results, filename="fig06_residual_analysis.png"):
    setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    for idx, otype in enumerate(["GEO","MEO","LEO"]):
        if otype not in fit_results or not fit_results[otype].get("best_result"): continue
        res = fit_results[otype]["best_result"].get("residuals", np.array([]))
        if len(res)==0: continue
        res_clip = np.clip(res, np.percentile(res, 1), np.percentile(res, 99))
        # 直方图
        ax = axes[0, idx]
        n, bins, patches = ax.hist(res_clip, bins=50, color=COLORS[otype], alpha=0.7, edgecolor="white", linewidth=0.5)
        ax.set_xlabel("残差 (km)"); ax.set_ylabel("频数")
        ax.set_title(f"{otype} 残差分布", fontweight="bold")
        ax.axvline(0, color="red", ls="--", alpha=0.7, lw=1.5)
        # 添加正态拟合曲线
        mu, sigma = np.mean(res_clip), np.std(res_clip, ddof=1)
        xg = np.linspace(mu-4*sigma, mu+4*sigma, 100)
        ax2 = ax.twinx()
        ax2.plot(xg, scipy_stats.norm.pdf(xg, mu, sigma)*len(res_clip)*(bins[1]-bins[0]),
                "r-", lw=1.5, alpha=0.7)
        ax2.set_ylabel(""); ax2.set_yticks([])
        # Q-Q图
        ax = axes[1, idx]
        scipy_stats.probplot(res_clip, dist="norm", plot=ax)
        ax.get_lines()[0].set_markerfacecolor(COLORS[otype])
        ax.get_lines()[0].set_markeredgecolor(COLORS[otype])
        ax.get_lines()[0].set_alpha(0.4); ax.get_lines()[0].set_markersize(2)
        ax.get_lines()[1].set_color("red"); ax.get_lines()[1].set_linewidth(1.5)
        ax.set_title(f"{otype} Q-Q图", fontweight="bold")
        ax.set_xlabel("理论分位数"); ax.set_ylabel("样本分位数")
    fig.suptitle("拟合残差诊断", fontsize=15, y=1.02, fontweight="bold")
    fig.tight_layout(); save_fig(fig, filename)

# ========== 图7: RTN分解 ==========
def plot_rtn_decomposition(decomp_results, filename="fig07_rtn_decomposition.png"):
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    comps = ["radial_km","along_track_km","cross_track_km"]
    clabels = ["径向 (Radial)","沿迹 (Along-Track)","法向 (Cross-Track)"]
    ccols = ["#E74C3C","#3498DB","#2ECC71"]
    for idx, otype in enumerate(["GEO","MEO","LEO"]):
        ax = axes[idx]; dc = decomp_results.get(otype,{})
        if not dc: ax.text(0.5,0.5,"数据不足",ha="center",va="center"); continue
        x = np.arange(len(comps)); w = 0.22
        for hi, h in enumerate(FORECAST_HORIZONS):
            if f"{h}d" not in dc: continue
            vals = [dc[f"{h}d"].get(c,0) for c in comps]
            bars = ax.bar(x+hi*w, vals, w, color=ccols, alpha=0.5+0.15*hi,
                         label=f"{h}天", edgecolor="white", linewidth=0.5)
            for bar, v in zip(bars, vals):
                if v > 0.1:
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05*max(vals),
                           f"{v:.1f}", ha="center", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x+w); ax.set_xticklabels(clabels, fontsize=9)
        ax.set_ylabel("误差 (km)"); ax.set_title(otype, fontweight="bold", fontsize=14)
        ax.legend(fontsize=8, framealpha=0.8)
    fig.suptitle("RTN坐标系误差分量分解（基于文献比例）", fontsize=15, y=1.03, fontweight="bold")
    fig.tight_layout(); save_fig(fig, filename)

# ========== 图8: Gaussian vs Bootstrap ==========
def plot_gaussian_vs_bootstrap(data_by_type, bootstrap_results, filename="fig08_gaussian_vs_bootstrap.png"):
    setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    for idx, otype in enumerate(["GEO","MEO","LEO"]):
        err = data_by_type.get(otype, np.array([]))
        if len(err)==0: continue
        mask = (err[:,0]>=2.5)&(err[:,0]<3.5)
        subset = err[mask,1]
        if len(subset)<10: continue
        subset_clip = np.clip(subset, 0, np.percentile(subset, 99))
        # 上行: 分布直方图
        ax = axes[0, idx]
        ax.hist(subset_clip, bins=50, density=True, alpha=0.55, color=COLORS[otype], edgecolor="white", linewidth=0.5, label="数据")
        mu, sigma = np.mean(subset_clip), np.std(subset_clip, ddof=1)
        xg = np.linspace(max(mu-4*sigma,0), mu+4*sigma, 200)
        ax.plot(xg, scipy_stats.norm.pdf(xg, mu, sigma), "r-", lw=2, label="正态拟合")
        kde = scipy_stats.gaussian_kde(subset_clip)
        ax.plot(xg, kde(xg), "k--", lw=1.5, label="KDE")
        ax.set_xlabel("位置误差 (km)"); ax.set_ylabel("密度")
        ax.set_title(f"{otype} (n={len(subset)}, 均值={mu:.2f}, σ={sigma:.2f})", fontweight="bold")
        ax.legend(fontsize=8, framealpha=0.8)
        # 下行: Bootstrap均值分布
        ax = axes[1, idx]
        bs = bootstrap_results.get(otype,{}).get("3d",{})
        bd = bs.get("boot_distribution", np.array([]))
        if len(bd)>0:
            ax.hist(bd, bins=50, density=True, alpha=0.5, color=COLORS["bootstrap"], edgecolor="white", linewidth=0.5, label="Bootstrap均值分布")
            mb, sb = np.mean(bd), np.std(bd, ddof=1)
            xg2 = np.linspace(mb-4*sb, mb+4*sb, 200)
            ax.plot(xg2, scipy_stats.norm.pdf(xg2, mb, sb), "r-", lw=2, label="Gaussian近似")
            ci = bs.get("ci_percentile",[0,0]); cg = bs.get("ci_gaussian",[0,0])
            ax.axvline(ci[0], color="purple", ls="--", lw=1.5, label="Bootstrap CI")
            ax.axvline(ci[1], color="purple", ls="--", lw=1.5)
            ax.axvline(cg[0], color="orange", ls=":", lw=1.5, label="Gaussian CI")
            ax.axvline(cg[1], color="orange", ls=":", lw=1.5)
            ax.text(0.02, 0.95, f"均值={mb:.2f}, SE={sb:.2f}",
                   transform=ax.transAxes, fontsize=8, va="top",
                   bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
        ax.set_xlabel("均值误差 (km)"); ax.set_ylabel("密度")
        ax.set_title("Bootstrap均值抽样分布 (3天预报)", fontweight="bold")
        ax.legend(fontsize=8, framealpha=0.8)
    fig.suptitle("Gaussian假设 vs Bootstrap非参数方法对比", fontsize=15, y=1.02, fontweight="bold")
    fig.tight_layout(); save_fig(fig, filename)

# ========== 生成所有图表 ==========
def generate_all_plots(error_data=None, fit_results=None, bootstrap_results=None,
                       stat_results=None, decomp_results=None, errors_by_horizon=None):
    print("\n" + "="*60)
    print("[生成图表]")
    print("="*60)
    paths = {}
    if error_data:
        paths["增长曲线"] = plot_error_growth(error_data, fit_results)
        if errors_by_horizon: paths["误差分布"] = plot_error_distribution(errors_by_horizon)
        if fit_results:
            paths["增长率"] = plot_growth_rate_comparison(fit_results)
            paths["残差"] = plot_residual_analysis(fit_results)
        if bootstrap_results:
            paths["Bootstrap CI"] = plot_bootstrap_ci(error_data, bootstrap_results)
            paths["Gaussian vs Bootstrap"] = plot_gaussian_vs_bootstrap(error_data, bootstrap_results)
        if stat_results: paths["统计检验"] = plot_statistical_test_results(stat_results)
        if decomp_results: paths["RTN分解"] = plot_rtn_decomposition(decomp_results)
    print(f"\n所有图表已保存至: {FIGURE_DIR}")
    return paths
