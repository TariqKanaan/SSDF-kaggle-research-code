"""Post-hoc resampling analysis of the stored calibration scores (no new simulation).

Usage:  python calibration_noise_analysis.py <results_dir> [out_csv]
<results_dir> is the folder written by run_b1v3_final.py + analyze_b1v3.py
(needs v2_calibration_scores.csv.gz, v2_thresholds.csv.gz, B1V3_calibration_target_PFA_per_seed.csv).

For each (session_spec, SNR, pipeline) it reports
  * ICC of the threshold-exceedance indicator within calibration seeds and the implied
    design effect / effective number of independent calibration rounds;
  * the spread of the achieved clean PFA caused by calibration noise alone, estimated by a
    seed-level (cluster) out-of-bag bootstrap: threshold = 0.95 quantile of a bootstrap sample of
    calibration seeds, PFA evaluated on the calibration seeds left out of that sample;
  * the observed test PFA, its test-seed standard error, and the z-score of (observed - 0.05)
    against the combined (calibration + test) standard deviation.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "B1V3_calibration_noise_analysis.csv"
NOMINAL, N_BOOT = 0.05, 4000
rng = np.random.default_rng(20261216)

cs = pd.read_csv(root / "v2_calibration_scores.csv.gz")
th = pd.read_csv(root / "v2_thresholds.csv.gz")
ps = pd.read_csv(root / "B1V3_calibration_target_PFA_per_seed.csv")
cs = cs[cs.persistence_w == 0]
PRIMARY = "random_balanced:13,20,30,50"
jobs = [(sp, snr, "XS-PH") for sp in sorted(cs.session_spec.unique()) for snr in (-9.0, -6.0)]
jobs += [(PRIMARY, snr, p) for snr in (-9.0, -6.0) for p in ("XS-fixed20", "XS-fixed50")]

rows = []
for spec, snr, pipe in jobs:
    g = cs[(cs.session_spec == spec) & (cs.snr_db == snr) & (cs.pipeline == pipe)]
    M = g.pivot(index="calibration_seed", columns="round", values="calibration_statistic").to_numpy()
    S, R = M.shape
    tau = np.quantile(M.ravel(), 1 - NOMINAL)
    tau_file = th[(th.session_spec == spec) & (th.snr_db == snr) & (th.pipeline == pipe)].threshold.iloc[0]
    ex = M > tau
    msb = R * ex.mean(1).var(ddof=1)
    msw = ex.var(1, ddof=1).mean()
    icc = max((msb - msw) / (msb + (R - 1) * msw), 0.0)
    deff = 1 + (R - 1) * icc
    pf = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, S, S)
        oob = np.setdiff1d(np.arange(S), idx)
        pf.append((M[oob] > np.quantile(M[idx].ravel(), 1 - NOMINAL)).mean())
    pf = np.array(pf)
    o = ps[(ps.session_spec == spec) & (ps.snr_db == snr) & (ps.pipeline == pipe)].pfa_clean_achieved
    se = o.std(ddof=1) / np.sqrt(len(o))
    sd = np.sqrt(pf.var() + se ** 2)
    rows.append(dict(session_spec=spec, snr_db=snr, pipeline=pipe, n_cal_seeds=S, n_cal_rounds=S * R,
                     threshold_matches_file=bool(abs(tau - tau_file) < 1e-9), icc=icc, design_effect=deff,
                     effective_cal_rounds=S * R / deff, oob_pfa_mean=pf.mean(), oob_pfa_sd=pf.std(),
                     oob_pfa_p05=np.percentile(pf, 5), oob_pfa_p95=np.percentile(pf, 95),
                     observed_test_pfa=o.mean(), test_se=se, combined_sd=sd,
                     z_obs_vs_nominal=(o.mean() - NOMINAL) / sd, p_oob_le_obs=(pf <= o.mean()).mean()))
res = pd.DataFrame(rows)
res.to_csv(out, index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.round(4).to_string(index=False))
print("written:", out)
