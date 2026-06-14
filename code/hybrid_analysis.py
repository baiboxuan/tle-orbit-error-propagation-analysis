"""
Hybrid analysis: real TLE differences (1d) + MC simulation (3d, 7d)
"""
import os, sys, numpy as np, pandas as pd
from datetime import timezone
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import load_snapshot_csv, load_tle_file, build_satrec_from_row
from propagator import propagate_to_epoch, position_error
from sgp4.api import Satrec
from config import SNAPSHOT_FILES, FORECAST_HORIZONS
from mc_propagation import monte_carlo_covariance_propagation

TLE_DIR = "C:/Users/xiepe/Desktop/新建文件夹(1)/新建文件夹/data/tle"

def main():
    print("="*60)
    print("HYBRID ANALYSIS: Real TLE Differences + MC Covariance Propagation")
    print("="*60)

    # Part 1: Load real TLE difference data
    print("\n--- Part 1: Real TLE Differences ---")
    tle_files = {
        "GEO": os.path.join(TLE_DIR, "GEO.tle"),
        "MEO": os.path.join(TLE_DIR, "BEIDOU.tle"),
    }
    real_errors = {}
    for otype, tle_path in tle_files.items():
        if not os.path.exists(tle_path):
            continue
        old_csv = load_snapshot_csv(SNAPSHOT_FILES[otype])
        new_tle = load_tle_file(tle_path)
        old_csv['EPOCH_DT'] = pd.to_datetime(old_csv['EPOCH']).dt.tz_localize('UTC')
        new_tle['EPOCH_DT'] = pd.to_datetime(new_tle['EPOCH_DT']).apply(lambda dt: dt.tz_localize('UTC') if dt.tzinfo is None else dt)

        errors = []
        for _, old_row in old_csv.iterrows():
            norad = old_row['NORAD_CAT_ID']
            new_match = new_tle[new_tle['NORAD_CAT_ID']==norad]
            if len(new_match)==0: continue
            new_row = new_match.iloc[0]
            dt_h = (new_row['EPOCH_DT'] - old_row['EPOCH_DT']).total_seconds()/3600
            if dt_h < 6: continue

            sat_old = build_satrec_from_row(old_row)
            sat_new = Satrec.twoline2rv(new_row['LINE1'], new_row['LINE2'])
            if not sat_old or not sat_new: continue
            new_epoch = new_row['EPOCH_DT'].to_pydatetime()
            pp = propagate_to_epoch(sat_old, new_epoch)
            pt = propagate_to_epoch(sat_new, new_epoch)
            if pp is None or pt is None: continue
            err = position_error(pp, pt)
            if err < 500:
                errors.append((dt_h/24, err))

        if errors:
            real_errors[otype] = np.array(errors)
            print(f"  {otype}: {len(errors)} real differences")

    # Part 2: Generate MC data for longer horizons
    print("\n--- Part 2: MC Covariance Propagation (3d, 7d) ---")
    mc_data = monte_carlo_covariance_propagation(
        {k: load_snapshot_csv(SNAPSHOT_FILES[k]) for k in ["GEO","LEO","MEO"]},
        n_samples=500,
        horizons=[3, 7],
        seed=42
    )

    # Part 3: Merge: use real data where available, MC for rest
    print("\n--- Part 3: Merged Analysis ---")
    merged = {}
    for otype in ["GEO", "MEO", "LEO"]:
        parts = []
        if otype in real_errors and len(real_errors[otype]) > 0:
            real = real_errors[otype]
            # Only keep data < 2.5 days (real data)
            real_short = real[real[:,0] < 2.5]
            if len(real_short) > 0:
                parts.append(real_short)
                print(f"  {otype}: {len(real_short)} real samples (dt<2.5d)")
        if otype in mc_data and len(mc_data[otype]) > 0:
            mc = mc_data[otype]
            mc_long = mc[mc[:,0] >= 2.0]
            if len(mc_long) > 0:
                parts.append(mc_long)
                print(f"  {otype}: {len(mc_long)} MC samples (dt>=2d)")
        if parts:
            merged[otype] = np.vstack(parts)
            print(f"  {otype} merged: {len(merged[otype])} total")

    # Run analysis
    print("\n--- Part 4: Full Statistical Analysis ---")
    from main import TLEAccuracyAnalysis
    analysis = TLEAccuracyAnalysis(mode="historical")
    analysis.error_data = merged
    analysis.organize_by_horizon()
    analysis.fit_error_models()
    analysis.run_bootstrap()
    analysis.run_statistical_tests()
    analysis.run_rtn_decomposition()
    analysis.generate_reports()
    print("\nHybrid analysis complete!")

if __name__ == "__main__":
    main()
