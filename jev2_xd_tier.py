 
import argparse, inspect, re, sys
import numpy as np
import xd_stage3_dense_probe_fusion as m


# XD fusion = "probe order on the VadCLIP scale" (per-video quantile mapping), averaged with VadCLIP (the 0.8362 setting)
def _build_scores_local(r, n, ts, q3, q9, mask, a, g):
    qmix = np.where(mask, q9, q3)
    qi = np.interp(np.arange(n), ts, qmix)
    qs = m.smooth(qi.astype(np.float32), 5)
    order = np.argsort(qs, kind="stable")
    qm = np.empty_like(r)
    qm[order] = np.sort(r)
    sc = (1 - a) * r + a * qm
    return sc * (m.topk_mean(r, 0.1) ** g) if g > 0 else sc
m.build_scores = _build_scores_local

# optional: decision-flip risk. R = 1 - |2*sigmoid(logit(p) - logit(tau)) - 1| : largest at the decision threshold.
_rsrc = inspect.getsource(m.run_rcsv_video)
_old = "    R_all = cfg.W_M * p1 * (~d_all) + cfg.W_F * (1 - p1) * d_all          # residual risk of the current decision\n"
assert _rsrc.count(_old) == 1, "run_rcsv_video source changed; cannot patch"
_new = ("    if RISK_MODE == 'flip':\n"
        "        _z = logit6(p1) - logit6(tau_p)\n"
        "        R_all = cfg.W_M * (1 - np.abs(np.tanh(_z / 2.0))) * (~d_all) + cfg.W_F * (1 - np.abs(np.tanh(_z / 2.0))) * d_all\n"
        "    else:\n" + "    " + _old)
_rsrc = _rsrc.replace(_old, _new)
m.RISK_MODE = "orig"
exec(compile(_rsrc, "run_rcsv_video_patched", "exec"), m.__dict__)

src = inspect.getsource(m.phase_tier)
key = "            fv = list(np.random.RandomState(cfg.SEED + f).permutation([v for v in vis if fold_of[v] == f]))\n"
assert src.count(key) == 1, "phase_tier source changed; cannot patch"
warm = '''            oth = [v for v in vis if fold_of[v] != f]
            for _pass in range(WARM_PASSES):                      # warm-up of the price mu on the OTHER fold (throwaway state)
                for v in oth:
                    run_rcsv_video(dump[v]["n"], P3[v][0], p1[v], tau_p[fold_of[v]], st, b)
            st["acc"] = st["esc"] = st["dfr"] = 0
'''
src = src.replace(key, warm + key)
src = src.replace("def phase_tier(args):", "def phase_tier_warm(args):")
src = src.replace('cfg.RESULT_PATH.replace(".json", "_tier.json")', 'cfg.RESULT_PATH.replace(".json", "_tier_warm.json")')
m.WARM_PASSES = 2
exec(compile(src, "phase_tier_warm", "exec"), m.__dict__)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=float, default=0.6)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--warm", type=int, default=0, help="warm-up passes of the price on the other fold (0 = off; it made no difference)")
    ap.add_argument("--risk", default="orig", choices=["orig", "flip"], help="HEDC risk: orig (cost-weighted p) or flip (closeness to the decision threshold)")
    ap.add_argument("--tier1", default="3f", choices=["3f", "base"], help="3f: cheap 3-frame probe everywhere, escalate to 9f | base: VadCLIP only is tier 1, escalate = run the 9f probe at selected segments")
    ap.add_argument("--varsigma", type=float, default=3.0, help="HEDC temporal influence range in segments (small = no spreading of picks)")
    args = ap.parse_args()
    m.WARM_PASSES = args.warm
    m.cfg.VARSIGMA = args.varsigma
    m.RISK_MODE = args.risk
    if args.tier1 == "base":
        _orig_bs = m.build_scores
        def _bs_base(r, n, ts, q3, q9, mask, a, g):
            if mask.sum() < 2:
                return _orig_bs(r, n, ts, q3, q9, mask, 0.0, g)          # no probe at all -> VadCLIP only
            # partial probing: segments that were NOT probed keep their exact VadCLIP score (no cross-video scale change);
            # at probed segments the probe rank is mapped onto the VadCLIP scale of those segments and averaged with VadCLIP.
            idx = np.asarray(ts)[mask].astype(int); qv = np.asarray(q9)[mask]
            mapped = np.empty(len(idx), np.float32); mapped[np.argsort(qv, kind="stable")] = np.sort(r[idx])
            d = np.zeros(n, np.float32); delta = a * (mapped - r[idx])
            d[idx] = delta
            idx2 = idx + 1; ok_ = idx2 < n
            d[idx2[ok_]] = delta[ok_]                                     # probe point covers its 2 segments (stride 2)
            return r + d
        m.build_scores = _bs_base
    m.phase_tier_warm(args)