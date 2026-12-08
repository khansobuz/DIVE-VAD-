 
import argparse, json, sys, os
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

W_M, W_F = 1.5, 1.0
BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50]


# ------------------------------------------------------------------ small helpers
def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit6(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def smooth(x, k=5):
    return x if len(x) <= k else np.convolve(x, np.ones(k) / k, mode="same")


def best_thr(scores, y):
    best, bt = -1.0, float(np.median(scores))
    for t in np.quantile(scores, np.linspace(0.5, 0.995, 100)):
        d = scores >= t
        tp = float((d & (y == 1)).sum()); fp = float((d & (y == 0)).sum()); fn = float((~d & (y == 1)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1.0)
        if f1 > best:
            best, bt = f1, float(t)
    return bt


def event_list(gt_seg):
    g = np.concatenate([[0], np.asarray(gt_seg).astype(int), [0]])
    return list(zip(np.where((g[1:] == 1) & (g[:-1] == 0))[0], np.where((g[1:] == 0) & (g[:-1] == 1))[0]))


def expand(s, L, rep):
    e = np.repeat(s, rep)
    return e[:L] if len(e) >= L else np.pad(e, (0, L - len(e)), mode="edge")


# ------------------------------------------------------------------ fusion (same as the frozen final settings)
def make_fuse(data, m, a, g):
    if data == "ucf":
        def fuse(r, n, ts, q):
            return m.build_scores(r, n, ts, q, q, np.zeros(len(ts), bool), a, g)
    else:                                             # XD: probe order on the VadCLIP scale, averaged with VadCLIP
        def topk_mean(s, frac=0.1):
            return float(np.sort(s)[-max(1, int(len(s) * frac)):].mean())

        def fuse(r, n, ts, q):
            qi = np.interp(np.arange(n), ts, q)
            qs = smooth(qi.astype(np.float32), 5)
            order = np.argsort(qs, kind="stable")
            qm = np.empty_like(r); qm[order] = np.sort(r)
            sc = (1 - a) * r + a * qm
            return sc * (topk_mean(r) ** g) if g > 0 else sc
    return fuse


# ------------------------------------------------------------------ per-point features and outcome labels
def point_cover(ts, n):
    ts = np.asarray(ts).astype(int)
    ends = np.concatenate([ts[1:], [n]])
    return [(int(s), int(e)) for s, e in zip(ts, ends)]


def point_features(D, tau, tier1):
    """features of every probe point of one video, using only information available BEFORE probing."""
    s0 = D["s_none"]; ts = np.asarray(D["ts"]).astype(int); n = D["n"]
    z_seg = logit6(s0) - logit6(tau)
    z = z_seg[ts]
    K = len(ts)
    cs = np.concatenate([[0], np.cumsum(z)])

    def wmean(w):
        lo = np.maximum(np.arange(K) - w, 0); hi = np.minimum(np.arange(K) + w + 1, K)
        return (cs[hi] - cs[lo]) / (hi - lo)

    def wmax(w):
        return np.array([z[max(0, i - w):i + w + 1].max() for i in range(K)])

    def wstd(w):
        return np.array([z[max(0, i - w):i + w + 1].std() for i in range(K)])

    cols = [z, np.abs(z), wmean(3), wmean(8), wmax(8), wstd(4),
            np.full(K, z_seg.max()), np.full(K, z_seg.mean()), np.full(K, (z_seg > 0).mean()),
            ts / max(n, 1)]
    if tier1 == "3f":
        q3 = logit6(D["q3"]); cols += [q3, np.abs(sig(q3) - s0[ts])]
    return np.column_stack(cols)


def point_outcomes(D, tau):
    ts = np.asarray(D["ts"]).astype(int)
    y = D["gt_seg"][ts].astype(int)
    d0 = (D["s_none"][ts] >= tau).astype(int); d1 = (D["s_all"][ts] >= tau).astype(int)
    rep = (d0 != y) & (d1 == y); dmg = (d0 == y) & (d1 != y)
    lab = np.full(len(ts), 2); lab[rep] = 0; lab[dmg] = 1
    return lab, d0


def fit_G(X, lab, model):
    if model == "lr":
        mu, sd = X.mean(0), X.std(0) + 1e-6
        clf = LogisticRegression(C=0.1, max_iter=500, class_weight=None).fit((X - mu) / sd, lab)
        return lambda Z: clf.predict_proba((Z - mu) / sd), clf.classes_
    clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=120, l2_regularization=1.0,
                                         min_samples_leaf=40, random_state=0).fit(X, lab)
    return clf.predict_proba, clf.classes_


def proba3(pred, classes, X):
    P = np.zeros((len(X), 3)); pp = pred(X)
    for j, c in enumerate(classes):
        P[:, int(c)] = pp[:, j]
    return P


def platt(scores, y, cap=200000):
    scores = np.asarray(scores, np.float64); y = np.asarray(y).astype(int)
    if len(scores) > cap:
        sel = np.random.RandomState(0).choice(len(scores), cap, replace=False); scores, y = scores[sel], y[sel]
    lr = LogisticRegression(C=1e3, max_iter=500).fit(logit6(scores).reshape(-1, 1), y)
    return lambda x: lr.predict_proba(logit6(np.asarray(x)).reshape(-1, 1))[:, 1]


# ------------------------------------------------------------------ the experiment
def run(DATA, rep_frames, args, log=print):
    vids = list(DATA)
    rng = np.random.RandomState(0)
    fold_of = {}
    for grp in ([v for v in vids if DATA[v]["gt_seg"].sum() == 0], [v for v in vids if DATA[v]["gt_seg"].sum() > 0]):
        grp = list(rng.permutation(grp))
        for k, v in enumerate(grp):
            fold_of[v] = k % args.nfold
    F = args.nfold

    tau, models = {}, {}
    DEV = {}                                           # per video: calibrated tier scores (calibration fitted on the OTHER folds)
    pts = {}                                           # per video: features, labels, EDC (filled per fold)
    stat = dict(rep=0, dmg=0, nei=0)
    for f in range(F):
        tr = [v for v in vids if fold_of[v] != f]; ev = [v for v in vids if fold_of[v] == f]
        y = np.concatenate([DATA[v]["gt_seg"] for v in tr]).astype(int)
        if args.calib == "on":                         # put tier-1 and the probed score on the same probability scale
            c0 = platt(np.concatenate([DATA[v]["s_none"] for v in tr]), y)
            c1 = platt(np.concatenate([DATA[v]["s_all"] for v in tr]), y)
            Dl = {v: dict(DATA[v], s_none=c0(DATA[v]["s_none"]).astype(np.float32), s_all=c1(DATA[v]["s_all"]).astype(np.float32)) for v in tr + ev}
        else:
            Dl = {v: DATA[v] for v in tr + ev}
        s = np.concatenate([Dl[v]["s_none"] for v in tr])
        tau[f] = best_thr(s, y)
        for v in ev:
            DEV[v] = Dl[v]
        Xtr, Ltr = [], []
        for v in tr:
            Xtr.append(point_features(Dl[v], tau[f], args.tier1)); Ltr.append(point_outcomes(Dl[v], tau[f])[0])
        Xtr = np.concatenate(Xtr); Ltr = np.concatenate(Ltr)
        stat["rep"] += int((Ltr == 0).sum()); stat["dmg"] += int((Ltr == 1).sum()); stat["nei"] += int((Ltr == 2).sum())
        pred, classes = fit_G(Xtr, Ltr, args.model)
        for v in ev:
            X = point_features(Dl[v], tau[f], args.tier1)
            lab, d0 = point_outcomes(Dl[v], tau[f])
            P = proba3(pred, classes, X)
            wrep = np.where(d0 == 0, W_M, W_F); wdmg = np.where(d0 == 0, W_F, W_M)
            edc = wrep * P[:, 0] - wdmg * P[:, 1]
            pts[v] = dict(edc=edc, unc=-np.abs(X[:, 1]), lab=lab)
    tot = stat["rep"] + stat["dmg"] + stat["nei"]
    log(f"training points over folds: {tot}  (repair {100*stat['rep']/tot:.1f}%, damage {100*stat['dmg']/tot:.1f}%, neither {100*stat['nei']/tot:.1f}%)")

    events = {v: event_list(DATA[v]["gt_seg"]) for v in vids}
    n_events = sum(len(e) for e in events.values())
    gtf = np.concatenate([DATA[v]["gt_frames"] for v in vids])

    def evaluate(sel):                                 # sel[v] = bool mask over the probe points of video v
        sc, rep_n, dmg_n, used = {}, 0, 0, 0
        for v in vids:
            D = DEV[v]; s = D["s_none"].copy()
            for k, (a_, b_) in enumerate(point_cover(D["ts"], D["n"])):
                if sel[v][k]:
                    s[a_:b_] = D["s_all"][a_:b_]
            sc[v] = s
            used += int(sel[v].sum()); rep_n += int((pts[v]["lab"][sel[v]] == 0).sum()); dmg_n += int((pts[v]["lab"][sel[v]] == 1).sum())
        pred = np.concatenate([expand(sc[v], len(DATA[v]["gt_frames"]), rep_frames) for v in vids])
        miss = sum(int(sc[v][a_:b_].max() < tau[fold_of[v]]) for v in vids for a_, b_ in events[v])
        return (average_precision_score(gtf, pred), roc_auc_score(gtf, pred), miss / max(n_events, 1),
                100.0 * (rep_n - dmg_n) / max(used, 1))

    none = {v: np.zeros(len(DATA[v]["ts"]), bool) for v in vids}
    allm = {v: np.ones(len(DATA[v]["ts"]), bool) for v in vids}
    a0 = evaluate(none); a1 = evaluate(allm)
    log(f"\nreference: tier-1 only (0% probes)   AP {a0[0]:.4f} | AUC {a0[1]:.4f} | missed events {100*a0[2]:.1f}%")
    log(f"reference: probe everywhere (100%)    AP {a1[0]:.4f} | AUC {a1[1]:.4f} | missed events {100*a1[2]:.1f}%")
    log(f"\n{'budget':>6} | {'method':<12s} {'AP':>7s} {'AUC':>7s} {'missed%':>8s} {'net/100probes':>14s}")
    rows = []
    for b in BUDGETS:
        sels = {m_: {} for m_ in ("random", "uncertainty", "learned EDC", "EDC+uncert.")}
        for f in range(F):
            ev = [v for v in vids if fold_of[v] == f]
            allp = [(v, k) for v in ev for k in range(len(DATA[v]["ts"]))]
            K = max(1, int(round(b * len(allp))))
            edc = np.array([pts[v]["edc"][k] for v, k in allp]); unc = np.array([pts[v]["unc"][k] for v, k in allp])
            r_e = np.argsort(np.argsort(-edc)); r_u = np.argsort(np.argsort(-unc))
            orders = {"random": np.random.RandomState(100 + f).permutation(len(allp)), "uncertainty": np.argsort(-unc, kind="stable"),
                      "learned EDC": np.argsort(-edc, kind="stable"), "EDC+uncert.": np.argsort(r_e + r_u, kind="stable")}
            for m_, order in orders.items():
                for v in ev:
                    sels[m_][v] = np.zeros(len(DATA[v]["ts"]), bool)
                for i in order[:K]:
                    v, k = allp[i]; sels[m_][v][k] = True
        # bootstrap over videos: 95% interval of net correction per 100 probes, and of (method - uncertainty)
        cnt = {m_: np.array([[int((pts[v]["lab"][sels[m_][v]] == 0).sum()), int((pts[v]["lab"][sels[m_][v]] == 1).sum()),
                              int(sels[m_][v].sum())] for v in vids], float) for m_ in sels}
        bs = np.random.RandomState(7).randint(0, len(vids), (args.boot, len(vids)))
        netb = {m_: 100.0 * (cnt[m_][bs, 0].sum(1) - cnt[m_][bs, 1].sum(1)) / np.maximum(cnt[m_][bs, 2].sum(1), 1) for m_ in sels}
        for m_ in sels:
            lo, hi = np.percentile(netb[m_], [2.5, 97.5])
            extra = ""
            if m_ != "uncertainty":
                dlo, dhi = np.percentile(netb[m_] - netb["uncertainty"], [2.5, 97.5]); extra = f"  | minus uncertainty: [{dlo:+.1f}, {dhi:+.1f}]"
            log(f"   net/100 probes 95% CI  {m_:<12s} [{lo:+.1f}, {hi:+.1f}]{extra}") if args.boot else None
        for m_ in sels:
            ap_, auc_, ms, net = evaluate(sels[m_])
            rows.append(dict(budget=b, method=m_, ap=ap_, auc=auc_, missed=ms, net_per100=net))
            log(f"{b:6.2f} | {m_:<12s} {ap_:7.4f} {auc_:7.4f} {100*ms:8.1f} {net:14.1f}")
        log("")
    return dict(ref_none=a0, ref_all=a1, rows=rows)


# ------------------------------------------------------------------ main: load data from the frozen stage-3 module
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["ucf", "xd"])
    ap.add_argument("--tier1", default=None, choices=["base", "3f"])
    ap.add_argument("--a", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--model", default="gb", choices=["gb", "lr"])
    ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap draws over videos (0 = off)")
    ap.add_argument("--calib", default="on", choices=["on", "off"], help="calibrate both tiers to probabilities (fitted on the other folds)")
    args = ap.parse_args()
    if args.tier1 is None:
        args.tier1 = "3f" if args.data == "ucf" else "base"
    if args.a is None:
        args.a = 0.8 if args.data == "ucf" else 0.6
    if args.gamma is None:
        args.gamma = 0.5 if args.data == "ucf" else 0.0
    sys.path.insert(0, os.getcwd())
    import torch
    m = __import__("ucf_stage3_dense_probe_fusion" if args.data == "ucf" else "xd_stage3_dense_probe_fusion")
    dump = torch.load(m.cfg.DUMP_PATH, weights_only=False)
    P3, P9 = m.load_probe_points(dump, "3f"), m.load_probe_points(dump, "9f")
    vis = [v for v in range(len(dump)) if v in P3 and v in P9 and np.array_equal(P3[v][0], P9[v][0])]
    print(f"{args.data}: videos with both probes {len(vis)}/{len(dump)} | tier1={args.tier1} a={args.a} gamma={args.gamma} model={args.model}")
    fuse = make_fuse(args.data, m, args.a, args.gamma)
    DATA = {}
    for v in vis:
        d = dump[v]; ts = np.asarray(P3[v][0]).astype(int); r = np.asarray(d["score"], np.float32); n = d["n"]
        s_all = np.asarray(fuse(r, n, ts, P9[v][1]), np.float32)
        s_none = np.asarray(fuse(r, n, ts, P3[v][1]), np.float32) if args.tier1 == "3f" else r
        DATA[v] = dict(ts=ts, n=n, s_none=s_none, s_all=s_all, q3=P3[v][1], gt_seg=np.asarray(d["gt_seg"]), gt_frames=np.asarray(d["gt_frames"]))
    res = run(DATA, m.cfg.REPEAT, args)
    out = os.path.join(os.path.dirname(m.cfg.DUMP_PATH) or ".", f"jev2_learned_budget_{args.data}_{args.tier1}_{args.model}_calib{args.calib}.json")
    with open(out, "w") as fh:
        json.dump(dict(args=vars(args), **{k: (v if k == "rows" else list(map(float, v))) for k, v in res.items()}), fh, indent=2)
    print("saved ->", out)


if __name__ == "__main__":
    main()
