"""
Dual-snapshot TLE difference analysis using real TLE format data
"""
import os, sys, numpy as np, pandas as pd
from datetime import timezone
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import load_snapshot_csv, load_tle_file, build_satrec_from_row
from propagator import propagate_to_epoch, position_error
from sgp4.api import Satrec
from config import SNAPSHOT_FILES, FORECAST_HORIZONS, OUTPUT_DIR

TLE_DIR = "C:/Users/xiepe/Desktop/新建文件夹(1)/新建文件夹/data/tle"

def to_utc(dt):
    if hasattr(dt, 'tzinfo') and dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    if hasattr(dt, 'tz'):
        try:
            return dt.tz_localize(None).replace(tzinfo=timezone.utc)
        except:
            return dt.to_pydatetime().replace(tzinfo=timezone.utc)
    return dt

def main():
    print("="*60)
    print("DUAL-SNAPSHOT TLE DIFFERENCE ANALYSIS")
    print("="*60)

    tle_files = {
        "GEO": os.path.join(TLE_DIR, "GEO.tle"),
        "MEO": os.path.join(TLE_DIR, "BEIDOU.tle"),
    }

    all_errors = {}

    for otype, tle_path in tle_files.items():
        if not os.path.exists(tle_path):
            print(f"\nNo TLE file for {otype}: {tle_path}")
            continue

        print(f"\n--- {otype} ---")
        print(f"  New (TLE): {tle_path}")

        # Load old CSV and new TLE
        old_csv = load_snapshot_csv(SNAPSHOT_FILES[otype])
        new_tle = load_tle_file(tle_path)
        print(f"  Old CSV: {len(old_csv)} satellites")
        print(f"  New TLE: {len(new_tle)} satellites")

        # Align timezones
        new_tle["EPOCH_DT"] = new_tle["EPOCH_DT"].apply(to_utc)

        errors = []
        matched = 0
        checked = 0

        for _, new_row in new_tle.iterrows():
            norad = new_row["NORAD_CAT_ID"]
            match = old_csv[old_csv["NORAD_CAT_ID"] == norad]
            if len(match) == 0:
                continue

            old_row = match.iloc[0]
            old_epoch = to_utc(old_row["EPOCH_DT"])
            new_epoch = new_row["EPOCH_DT"]

            dt_days = (new_epoch - old_epoch).total_seconds() / 86400.0
            if dt_days < 0.2 or dt_days > 30:
                continue

            checked += 1

            # Build Satrec for old (from CSV via constructor) and new (from TLE)
            try:
                sat_old = build_satrec_from_row(old_row)
                sat_new = Satrec.twoline2rv(new_row["LINE1"], new_row["LINE2"])
            except Exception as e:
                continue

            if sat_old is None or sat_new is None:
                continue

            pos_pred = propagate_to_epoch(sat_old, new_epoch)
            pos_true = propagate_to_epoch(sat_new, new_epoch)

            if pos_pred is None or pos_true is None:
                continue

            err = position_error(pos_pred, pos_true)
            if not np.isnan(err) and 0.01 < err < 500:
                errors.append((dt_days, err))
                matched += 1

        if errors:
            err_arr = np.array(errors)
            all_errors[otype] = err_arr
            print(f"  Checked: {checked}, Valid: {matched}")
            for h in FORECAST_HORIZONS:
                mask = (err_arr[:,0] >= h-0.5) & (err_arr[:,0] < h+0.5)
                subset = err_arr[mask, 1]
                if len(subset) > 0:
                    print(f"    {h}d: n={len(subset)}, mean={np.mean(subset):.2f}km, median={np.median(subset):.2f}km")
                else:
                    # 如果没有精确匹配，显示附近的值
                    nearby = err_arr[(err_arr[:,0] >= h*0.5) & (err_arr[:,0] < h*1.5)]
                    if len(nearby) > 0:
                        print(f"    ~{h}d: n={len(nearby)}, mean={np.mean(nearby[:,1]):.2f}km, range=[{h*0.5:.1f},{h*1.5:.1f}]d")
        else:
            print(f"  No valid matches")

    if not all_errors:
        print("\nNo valid difference data. Need longer time gaps between snapshots.")
        print("Will use MC simulation instead.")
        return

    print(f"\n{'='*60}")
    print(f"Running full analysis with real TLE difference data")
    print(f"{'='*60}")

    from main import TLEAccuracyAnalysis
    analysis = TLEAccuracyAnalysis(mode="historical")
    analysis.error_data = all_errors
    analysis.snapshot_data = {}
    analysis.organize_by_horizon()
    analysis.fit_error_models()
    analysis.run_bootstrap()
    analysis.run_statistical_tests()
    analysis.run_rtn_decomposition()
    analysis.generate_reports()
    print("\nDual-snapshot analysis complete!")

if __name__ == "__main__":
    main()
