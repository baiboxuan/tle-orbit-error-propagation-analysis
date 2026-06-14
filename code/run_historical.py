"""
TLE历史数据差分法分析 —— 数据到了直接运行
用法: python run_historical.py
"""
import os, sys, time, glob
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

import numpy as np
import pandas as pd
from datetime import timezone, timedelta

from data_loader import load_snapshot_csv, load_tle_file, build_satrec_from_row
from propagator import propagate_to_epoch, position_error
from sgp4.api import Satrec
from config import SNAPSHOT_FILES, FORECAST_HORIZONS, FIGURE_DIR

HISTORICAL_DIR = "C:/Users/xiepe/Desktop/新建文件夹(1)/新建文件夹/data/historical_tle"

def to_utc(dt):
    if hasattr(dt, 'tzinfo') and dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    if hasattr(dt, 'tz') and dt.tz is None:
        try:
            return dt.tz_localize('UTC')
        except:
            return dt.to_pydatetime().replace(tzinfo=timezone.utc)
    return dt

def main():
    t0 = time.time()
    print("="*60)
    print("TLE HISTORICAL DIFFERENCE ANALYSIS")
    print("="*60)

    # Check data directory
    if not os.path.exists(HISTORICAL_DIR):
        os.makedirs(HISTORICAL_DIR)
        print(f"Created: {HISTORICAL_DIR}")
        print("Please place TLE files there and re-run.")
        return

    tle_files = glob.glob(os.path.join(HISTORICAL_DIR, "*.txt"))
    if not tle_files:
        print(f"No .txt files found in {HISTORICAL_DIR}")
        print("Please download TLE data first.")
        return

    print(f"Found {len(tle_files)} TLE files:")
    for f in tle_files:
        print(f"  {os.path.basename(f)}")

    # Load original snapshot data
    print("\nLoading original snapshots...")
    snapshots = {}
    for otype in ["GEO", "LEO", "MEO"]:
        snapshots[otype] = load_snapshot_csv(SNAPSHOT_FILES[otype])
        snapshots[otype]['EPOCH_DT'] = pd.to_datetime(snapshots[otype]['EPOCH']).dt.tz_localize('UTC')
        print(f"  {otype}: {len(snapshots[otype])} satellites")

    # Load all historical TLE data
    print("\nLoading historical TLE data...")
    hist_records = []
    for fpath in tle_files:
        df = load_tle_file(fpath)
        if len(df) > 0:
            df['EPOCH_DT'] = df['EPOCH_DT'].apply(to_utc)
            df['SOURCE_FILE'] = os.path.basename(fpath)
            hist_records.append(df)
            print(f"  {os.path.basename(fpath)}: {len(df)} TLE records")

    if not hist_records:
        print("No valid TLE records found!")
        return

    hist_all = pd.concat(hist_records, ignore_index=True)
    print(f"  Total historical records: {len(hist_all)}")

    # Compute errors: for each satellite, propagate from each TLE to each later TLE
    all_errors = {"GEO": [], "MEO": [], "LEO": []}

    for norad_id, group in hist_all.groupby("NORAD_CAT_ID"):
        group = group.sort_values('EPOCH_DT')
        if len(group) < 2:
            continue

        # Determine orbit type
        mean_motion = group['MEAN_MOTION'].iloc[0]
        if 0.98 <= mean_motion <= 1.01:
            otype = "GEO"
        elif 1.5 <= mean_motion <= 2.5:
            otype = "MEO"
        elif 10.0 <= mean_motion <= 16.0:
            otype = "LEO"
        else:
            continue

        # For each pair of TLEs
        for i in range(len(group)):
            row_i = group.iloc[i]
            sat_i = Satrec.twoline2rv(row_i['LINE1'], row_i['LINE2'])
            epoch_i = row_i['EPOCH_DT']

            for j in range(i+1, len(group)):
                row_j = group.iloc[j]
                epoch_j = row_j['EPOCH_DT']
                dt_days = (epoch_j - epoch_i).total_seconds() / 86400.0

                if dt_days < 0.2:
                    continue

                # Propagate from TLE_i to epoch_j
                pos_pred = propagate_to_epoch(sat_i, epoch_j)
                if pos_pred is None:
                    continue

                # True position from TLE_j at its own epoch
                sat_j = Satrec.twoline2rv(row_j['LINE1'], row_j['LINE2'])
                pos_true = propagate_to_epoch(sat_j, epoch_j)
                if pos_true is None:
                    continue

                err = position_error(pos_pred, pos_true)
                if not np.isnan(err) and 0.01 < err < 1000:
                    all_errors[otype].append((dt_days, err))

    # Convert to arrays
    error_data = {}
    for otype in ["GEO", "MEO", "LEO"]:
        if all_errors[otype]:
            error_data[otype] = np.array(all_errors[otype])
            print(f"\n{otype}: {len(error_data[otype])} error pairs")
            for h in FORECAST_HORIZONS:
                mask = (error_data[otype][:,0] >= h-0.5) & (error_data[otype][:,0] < h+0.5)
                subset = error_data[otype][mask,1]
                if len(subset) > 0:
                    print(f"  {h}d: n={len(subset)}, mean={np.mean(subset):.2f}km, "
                          f"median={np.median(subset):.2f}km, std={np.std(subset,ddof=1):.2f}km")
        else:
            print(f"\n{otype}: No error data")

    if not any(len(v) > 0 for v in error_data.values()):
        print("\nNo valid error data computed!")
        return

    # Run full analysis
    print("\n" + "="*60)
    print("RUNNING FULL ANALYSIS PIPELINE")
    print("="*60)

    from main import TLEAccuracyAnalysis

    a = TLEAccuracyAnalysis(mode='historical')
    a.error_data = error_data
    a.organize_by_horizon()
    a.fit_error_models()
    a.run_bootstrap()
    a.run_statistical_tests()
    a.run_rtn_decomposition()
    a.generate_reports()

    print(f"\n{'='*60}")
    print(f"ANALYSIS COMPLETE! Total time: {time.time()-t0:.1f}s")
    print(f"Figures: {FIGURE_DIR}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
