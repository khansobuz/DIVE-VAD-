 
import os
import sys
import json
import math
import argparse
import random
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
class Cfg:
    PROJECT_DIR = r"/home/sabuj_khan/research/projects/JEV_VAD"
    OUT_DIR     = os.path.join(PROJECT_DIR, "outputs_xd")
    DUMP_PATH   = os.path.join(OUT_DIR, "xd_stage1_test_dump.pt")
    CACHE_DIR   = os.path.join(OUT_DIR, "xd_jev_cache")
    RESULT_PATH = os.path.join(OUT_DIR, "xd_stage2_results.json")

    MLLM_PATH   = r"/home/sabuj_khan/research/projects/DMN/Qwen_7B"
    ROOT_VIDEOS = r"/home/sabuj_khan/research/projects/DMN/XD_V/Videos"

    REPEAT = 16                       # frames per segment (VadCLIP feature stride)
    SEED   = 1234

    # ---- JEV / logging policy (cache phase) ----
    N_HYP        = 2                  # top-n categories + open hypothesis
    NEIGH        = 2                  # N(t) = t-2..t+2
    SIGMA_BINS   = [0.01, 0.06, 0.20, 0.20, 0.10]   # sigma_t by raw score bin [0,.2,.4,.6,.8,1]
    SIGMA_EDGES  = [0.2, 0.4, 0.6, 0.8]
    MAX_SEG_PER_VIDEO = 12
    K_ACT        = 2                  # logged actions per selected segment (uniform, w/o replacement)
    MAX_NEW_TOK  = 64
    MIN_PIXELS   = 32 * 28 * 28
    MAX_PIXELS   = 96 * 28 * 28
    VALID_MASS   = 0.30               # min prob mass on option tokens, else response is invalid

    # ---- evidence operations E ----
    OPS      = ["base", "back", "fwd", "dense"]
    K_CMP    = [1.0, 1.3, 1.3, 1.8]
    K_LAT    = [0.0, 0.0, 1.0, 0.3]
    BETA     = 0.5

    # ---- learning ----
    W_CLIP   = 20.0                   # \bar w
    KP       = 32                     # bottleneck of k_t
    NFOLD    = 2

    # ---- HEDC / RCSV ----
    W_M, W_F = 1.5, 1.0               # missed-anomaly / false-alarm costs
    VARSIGMA = 3.0                    # temporal influence range
    WIN_L    = 16                     # causal window
    MU0, ETA_MU, BUDGET_B = 0.02, 0.05, 0.06
    LAM0, ETA_LAM, ALPHA, LAM_LO, LAM_HI = 0.02, 0.01, 0.10, 0.0, 0.5
    AUDIT_RATE = 0.3


cfg = Cfg()

CATS = ["Fighting", "Shooting", "Riot", "Abuse", "Car accident", "Explosion"]     # XD-Violence anomaly classes
NC = len(CATS)
LETTERS = [chr(ord("A") + i) for i in range(NC + 1)]      # A..F categories, G = other
PHASES = ["before onset", "onset", "ongoing", "aftermath", "none"]
NOPT = [2, 2, NC + 1, 5]                                  # options per question
JDIM = sum(NOPT)                                           # 2+2+7+5 = 16
ENC_DIM = 3 + 1 + len(cfg.OPS) + 1                         # hyp rank onehot, hyp prob, op onehot, cost


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def kappa(op):
    return cfg.K_CMP[op] + cfg.BETA * cfg.K_LAT[op]


# ══════════════════════════════════════════════════════════════
# PART A — CACHE PHASE (Qwen2.5-VL as JEV + evidence describer)
# ══════════════════════════════════════════════════════════════
class QwenJEV:
    def __init__(self, path):
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from qwen_vl_utils import process_vision_info
        self.process_vision_info = process_vision_info
        self.processor = AutoProcessor.from_pretrained(
            path, min_pixels=cfg.MIN_PIXELS, max_pixels=cfg.MAX_PIXELS, trust_remote_code=True)
        self.tok = self.processor.tokenizer
        self.tok.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.dev = next(self.model.parameters()).device
        self.digit_ids = [self._tid(str(i)) for i in range(10)]
        self.letter_ids = [self._tid(c) for c in LETTERS]
        self.questions = [
            ("Question: Is violence or an abnormal event (fighting, shooting, riot, abuse, car accident, explosion) present in the TARGET segment? "
             "Answer 0 for no, 1 for yes. Reply with one digit.", self.digit_ids[:2]),
            ("Question: Is the available evidence sufficient to decide whether the TARGET segment is anomalous? "
             "Answer 0 for insufficient, 1 for sufficient. Reply with one digit.", self.digit_ids[:2]),
            ("Question: What is the most likely anomaly category? " +
             ", ".join(f"{LETTERS[i]}={c}" for i, c in enumerate(CATS)) + f", {LETTERS[NC]}=other. "
             "Reply with one letter.", self.letter_ids),
            ("Question: What is the temporal phase of the TARGET segment? "
             "0=before onset, 1=onset, 2=ongoing, 3=aftermath, 4=none. Reply with one digit.", self.digit_ids[:5]),
        ]

    def _tid(self, s):
        ids = self.tok.encode(s, add_special_tokens=False)
        assert len(ids) >= 1
        return ids[0]

    @torch.no_grad()
    def jev(self, ctx):
        """4 structured questions in one batched forward -> (j in R^23, mask in {0,1}^4)."""
        texts = []
        for q, _ in self.questions:
            msgs = [{"role": "user", "content": [{"type": "text", "text": ctx + "\n" + q}]}]
            texts.append(self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        inp = self.tok(texts, return_tensors="pt", padding=True).to(self.dev)
        logits = self.model(**inp).logits[:, -1, :].float()
        logp = torch.log_softmax(logits, -1)
        j, m = [], []
        for qi, (_, ids) in enumerate(self.questions):
            lp = logp[qi, ids]
            mass = float(torch.logsumexp(lp, 0).exp())
            if mass >= cfg.VALID_MASS:
                j.append(torch.softmax(lp, 0).cpu().numpy()); m.append(1.0)
            else:
                j.append(np.full(len(ids), 1.0 / len(ids), np.float32)); m.append(0.0)
        return np.concatenate(j).astype(np.float32), np.array(m, np.float32)

    @torch.no_grad()
    def describe(self, frames, hyp_text):
        content = [{"type": "image", "image": f} for f in frames]
        content.append({"type": "text", "text":
                        "These are consecutive frames from a video. " + hyp_text +
                        " Describe in two short sentences what people and objects are doing and "
                        "any evidence for or against violence or an abnormal event."})
        msgs = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        img, vid = self.process_vision_info(msgs)
        inp = self.processor(text=[text], images=img, videos=vid, padding=True, return_tensors="pt").to(self.dev)
        out = self.model.generate(**inp, max_new_tokens=cfg.MAX_NEW_TOK, do_sample=False)
        out = out[:, inp.input_ids.shape[1]:]
        return self.processor.batch_decode(out, skip_special_tokens=True)[0].strip()


_VIDEO_INDEX = {}


def find_video(stem):
    if not _VIDEO_INDEX:                                  # built once (XD has ~4000 files)
        for root, _, files in os.walk(cfg.ROOT_VIDEOS):
            for f in files:
                if f.lower().endswith((".mp4", ".avi", ".mkv", ".flv", ".webm")):
                    _VIDEO_INDEX.setdefault(os.path.splitext(f)[0], os.path.join(root, f))
        print(f"video files indexed: {len(_VIDEO_INDEX)}")
    return _VIDEO_INDEX.get(stem)


def op_frame_idx(t, op, nfr):
    R = cfg.REPEAT
    if op == "base":
        a, b, k = t - 1, t + 2, 8
    elif op == "back":
        a, b, k = t - 4, t + 1, 8
    elif op == "fwd":
        a, b, k = t, t + 5, 8
    else:  # dense
        a, b, k = t - 1, t + 2, 16
    s, e = max(0, a * R), min(nfr, b * R)
    if e - s < 2:
        s, e = max(0, nfr - 2), nfr
    return np.linspace(s, e - 1, k).round().astype(int)


def make_ctx(scores, t, n):
    lo, hi = max(0, t - cfg.NEIGH), min(n - 1, t + cfg.NEIGH)
    parts = [(f"*{scores[i]:.2f}*" if i == t else f"{scores[i]:.2f}") for i in range(lo, hi + 1)]
    return ("A video anomaly detector gave these anomaly scores (0 normal, 1 anomalous) for consecutive "
            "short segments (about 0.5 s); the TARGET segment is marked with *: " + " ".join(parts) + ".")


def cache_phase(args):
    import cv2
    from PIL import Image
    seed_all(cfg.SEED)
    dump = torch.load(cfg.DUMP_PATH, weights_only=False)
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    qwen = QwenJEV(cfg.MLLM_PATH)
    order = list(range(len(dump)))
    if args.max_videos:
        order = order[:args.max_videos]
    order = [vi for vi in order if vi % args.nshard == args.shard]      # 2-GPU split: --shard 0/1 --nshard 2
    n_hyp_total = 0

    for ii, vi in enumerate(order):
        v = dump[vi]
        out_path = os.path.join(cfg.CACHE_DIR, v["stem"] + ".pt")
        if os.path.exists(out_path):
            continue
        n, r = v["n"], v["score"]
        rng = np.random.RandomState(cfg.SEED + vi)
        bins = np.digitize(r, cfg.SIGMA_EDGES)
        sigma = np.array(cfg.SIGMA_BINS)[bins] * args.sigma_scale
        sigma = np.clip(sigma, 0.0, 1.0)
        sel = np.where(rng.rand(n) < sigma)[0]
        if len(sel) > cfg.MAX_SEG_PER_VIDEO:
            sel = np.sort(rng.choice(sel, cfg.MAX_SEG_PER_VIDEO, replace=False))

        vpath = find_video(v["stem"])
        records = []
        if vpath is None:
            print(f"[{ii+1}/{len(order)}] {v['stem']}: video not found -> empty cache")
        else:
            cap = cv2.VideoCapture(vpath)
            nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for t in sel:
                t = int(t)
                ctx0 = make_ctx(r, t, n)
                j0, m0 = qwen.jev(ctx0)
                q3 = j0[4:4 + NC + 1]
                top = np.argsort(-q3[:NC])[:cfg.N_HYP]
                hyps = [(int(c), float(q3[c])) for c in top] + [(-1, float(q3[NC]))]   # (-1 = open)
                acts = []
                for hr, (hc, hp) in enumerate(hyps):
                    for oi, op in enumerate(cfg.OPS):
                        if op == "fwd" and t + 5 > n:
                            continue
                        acts.append((hr, hc, hp, oi))
                kact = min(cfg.K_ACT, len(acts))
                pick = rng.choice(len(acts), kact, replace=False)
                rec = dict(t=t, sigma=float(sigma[t]), nA=len(acts), kact=kact, j0=j0, m0=m0, actions=[])
                for pi in pick:
                    hr, hc, hp, oi = acts[pi]
                    idx = op_frame_idx(t, cfg.OPS[oi], nfr)
                    frames = []
                    for fi in idx:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                        ok, fr = cap.read()
                        if ok:
                            frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                    if len(frames) < 2:
                        continue
                    htxt = (f"Check whether the frames show {CATS[hc]}." if hc >= 0 else
                            "Check for any other unusual, dangerous or criminal event.")
                    cap_txt = qwen.describe(frames, htxt)
                    ctx1 = ctx0 + f" Visual description of selected frames (hypothesis: " \
                                  f"{CATS[hc] if hc >= 0 else 'other'}, evidence: {cfg.OPS[oi]}): {cap_txt}"
                    j1, m1 = qwen.jev(ctx1)
                    rec["actions"].append(dict(hyp_rank=hr, hyp_cat=hc, hyp_prob=hp, op=oi,
                                               j1=j1, m1=m1, caption=cap_txt))
                if rec["actions"]:
                    records.append(rec)
            cap.release()
        torch.save(dict(stem=v["stem"], records=records), out_path)
        n_act = sum(len(x["actions"]) for x in records)
        n_hyp_total += n_act
        print(f"[{ii+1}/{len(order)}] {v['stem']}: segs={len(records)} actions={n_act} (total {n_hyp_total})", flush=True)
    print("cache phase done ->", cfg.CACHE_DIR)


# ══════════════════════════════════════════════════════════════
# PART B — EVAL PHASE (learning + HEDC + RCSV replay)
# ══════════════════════════════════════════════════════════════
def mlp(i, h, o, drop=0.2):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, o))


class KProj(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(512)
        self.fc = nn.Linear(512, cfg.KP)

    def forward(self, k):
        return self.fc(self.ln(k))


class Psi(nn.Module):
    """Fusion Psi_phi(p, j1, k): residual on the VadCLIP logit, zero-initialised (starts equal to base)."""
    def __init__(self):
        super().__init__()
        self.kp = KProj()
        self.f = mlp(1 + cfg.KP + JDIM + 4, 128, 1)
        nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)

    def forward(self, plog, k, j1, m1):
        x = torch.cat([plog.unsqueeze(1), self.kp(k), j1, m1], 1)
        return plog + self.f(x).squeeze(1)


class CorrNet(nn.Module):
    """G_theta([z; enc(a)]) -> logits of (repair, damage, neither)."""
    def __init__(self):
        super().__init__()
        self.kp = KProj()
        self.f = mlp(1 + cfg.KP + JDIM + 4 + ENC_DIM, 128, 3)

    def forward(self, plog, k, j0, m0, enc):
        return self.f(torch.cat([plog.unsqueeze(1), self.kp(k), j0, m0, enc], 1))


def fit_platt(r, y):
    if len(r) > 300000:
        sel = np.random.RandomState(0).choice(len(r), 300000, replace=False)
        r, y = r[sel], y[sel]
    lr = LogisticRegression(C=1e3, max_iter=500).fit(logit(r).reshape(-1, 1), y)
    return lambda x: lr.predict_proba(logit(np.asarray(x)).reshape(-1, 1))[:, 1]


def best_tau(p, y):
    best, bt = -1, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        d = p >= t
        tp = (d & (y == 1)).sum(); fp = (d & (y == 0)).sum(); fn = (~d & (y == 1)).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best:
            best, bt = f1, t
    return float(bt)


def load_samples(dump, vis):
    """One sample = one logged (segment, action)."""
    S = []
    for vi in vis:
        cp = os.path.join(cfg.CACHE_DIR, dump[vi]["stem"] + ".pt")
        if not os.path.exists(cp):
            continue
        for rec in torch.load(cp, weights_only=False)["records"]:
            for a in rec["actions"]:
                S.append(dict(vi=vi, t=rec["t"], sigma=rec["sigma"], kact=rec["kact"], nA=rec["nA"],
                              j0=rec["j0"], m0=rec["m0"], j1=a["j1"], m1=a["m1"],
                              hyp_rank=a["hyp_rank"], hyp_prob=a["hyp_prob"], op=a["op"]))
    return S


def to_tensors(S, dump, calib):
    N = len(S)
    r = np.array([dump[s["vi"]]["score"][s["t"]] for s in S], np.float32)
    y = np.array([dump[s["vi"]]["gt_seg"][s["t"]] for s in S], np.float32)
    k = np.stack([dump[s["vi"]]["feat"][s["t"]].astype(np.float32) for s in S]) if N else np.zeros((0, 512), np.float32)
    p = calib(r) if N else np.zeros(0)
    enc = np.zeros((N, ENC_DIM), np.float32)
    for i, s in enumerate(S):
        enc[i, s["hyp_rank"]] = 1.0
        enc[i, 3] = s["hyp_prob"]
        enc[i, 4 + s["op"]] = 1.0
        enc[i, -1] = kappa(s["op"]) / 3.0
    # importance weights: pi_tar = 1/|A| (every segment verified, uniform action),
    # pi_log = sigma * kact/|A|  ->  ratio = 1/(sigma*kact); clipped at w_bar, normalised to mean 1
    w = np.array([min(cfg.W_CLIP, 1.0 / max(s["sigma"] * s["kact"], 1e-3)) for s in S], np.float32)
    w = w / max(w.mean(), 1e-8) if N else w
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    return dict(N=N, p=p, plog=f(logit(p)), y=f(y), k=f(k), enc=f(enc), w=f(w),
                j0=f(np.stack([s["j0"] for s in S])) if N else f(np.zeros((0, JDIM))),
                m0=f(np.stack([s["m0"] for s in S])) if N else f(np.zeros((0, 4))),
                j1=f(np.stack([s["j1"] for s in S])) if N else f(np.zeros((0, JDIM))),
                m1=f(np.stack([s["m1"] for s in S])) if N else f(np.zeros((0, 4))),
                vi=np.array([s["vi"] for s in S]), t=np.array([s["t"] for s in S]),
                op=np.array([s["op"] for s in S]))


def sub(T, idx):
    idx = np.asarray(idx)
    out = {}
    for kk, vv in T.items():
        if kk == "N":
            out[kk] = len(idx)
        elif isinstance(vv, torch.Tensor):
            out[kk] = vv[idx]
        else:
            out[kk] = vv[idx]
    return out


def fit_psi(T, epochs=60, seed=0):
    torch.manual_seed(seed)
    m = Psi(); opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-2)
    N = T["N"]
    for ep in range(epochs):
        m.train(); perm = torch.randperm(N)
        for b in range(0, N, 256):
            ix = perm[b:b + 256]
            out = m(T["plog"][ix], T["k"][ix], T["j1"][ix], T["m1"][ix])
            loss = (F.binary_cross_entropy_with_logits(out, T["y"][ix], reduction="none") * T["w"][ix]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


@torch.no_grad()
def psi_prob(m, T):
    return torch.sigmoid(m(T["plog"], T["k"], T["j1"], T["m1"])).numpy()


def psi_features(T):
    """small feature set for the regularised verifier: base logit + the Qwen answers AFTER the verification action."""
    j1 = T["j1"].numpy().astype(np.float64); m1 = T["m1"].numpy().astype(np.float64)
    lg = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4)))
    yes = j1[:, 1]; suff = j1[:, 3]
    cmax = j1[:, 4:4 + NOPT[2] - 1].max(1)
    plog = T["plog"].numpy().astype(np.float64)
    return np.column_stack([plog, lg(yes), lg(suff), lg(cmax), lg(yes) * plog, m1])


def fit_psi_lr(T, C=0.1):
    from sklearn.linear_model import LogisticRegression
    X = psi_features(T); mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=500)
    clf.fit((X - mu) / sd, (T["y"].numpy() > 0.5).astype(int), sample_weight=T["w"].numpy())
    return dict(clf=clf, mu=mu, sd=sd)


def psi_prob_lr(g, T):
    return g["clf"].predict_proba((psi_features(T) - g["mu"]) / g["sd"])[:, 1]


def outcome_labels(p, pv, y, tau, tau_v):
    d = (p >= tau).astype(int); v = (pv >= tau_v).astype(int); yy = y.astype(int)
    lab = np.full(len(y), 2)
    lab[(v == yy) & (d != yy)] = 0     # repair
    lab[(d == yy) & (v != yy)] = 1     # damage
    return lab


def fit_corr(T, lab, epochs=80, seed=0):
    torch.manual_seed(seed)
    g = CorrNet(); opt = torch.optim.AdamW(g.parameters(), lr=2e-3, weight_decay=1e-2)
    lab_t = torch.tensor(lab, dtype=torch.long); N = T["N"]
    for ep in range(epochs):
        g.train(); perm = torch.randperm(N)
        for b in range(0, N, 256):
            ix = perm[b:b + 256]
            lg = g(T["plog"][ix], T["k"][ix], T["j0"][ix], T["m0"][ix], T["enc"][ix])
            loss = (F.cross_entropy(lg, lab_t[ix], reduction="none") * T["w"][ix]).mean()   # L_corr
            opt.zero_grad(); loss.backward(); opt.step()
    g.eval()
    return g


@torch.no_grad()
def corr_probs(g, T):
    return torch.softmax(g(T["plog"], T["k"], T["j0"], T["m0"], T["enc"]), -1).numpy()


def corr_features(T):
    """small hand-made feature set for the regularised correctability model (no 512-d video feature)."""
    p = np.clip(T["p"].astype(np.float64), 1e-4, 1 - 1e-4)
    u = 1 - np.abs(2 * p - 1)
    j0 = T["j0"].numpy().astype(np.float64)
    yes = j0[:, 1]; suff = j0[:, 3]
    ncat = NOPT[2] - 1
    cmax = j0[:, 4:4 + ncat].max(1)
    y_ = np.clip(yes, 1e-4, 1 - 1e-4)
    ent = -(y_ * np.log(y_) + (1 - y_) * np.log(1 - y_))
    d = np.abs(yes - p)
    enc = T["enc"].numpy().astype(np.float64)
    X = np.column_stack([u, np.log(p / (1 - p)), d, yes, suff, cmax, ent, u * yes, u * d, u * suff, enc])
    return X


def fit_corr_lr(T, lab, C=0.1):
    X = corr_features(T)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=2000)
    clf.fit((X - mu) / sd, lab, sample_weight=T["w"].numpy())
    return dict(clf=clf, mu=mu, sd=sd)


def corr_probs_lr(g, T):
    X = (corr_features(T) - g["mu"]) / g["sd"]
    pr = g["clf"].predict_proba(X)
    out = np.zeros((len(X), 3))
    for j, c in enumerate(g["clf"].classes_):            # classes 0 repair, 1 damage, 2 neither
        out[:, int(c)] = pr[:, j]
    return out


def run_policy(n, p0, acts_by_t, gt_seg, tau, tau_v, st, rng):
    """HEDC marginal-gain greedy + RCSV Accept/Escalate/Defer for one video (streaming order)."""
    wmax = max(cfg.W_M, cfg.W_F)
    pcur = p0.copy(); surv = np.ones(n)
    esc = acc = dfr = 0
    for t in range(n):
        cost = 0.0
        acts = acts_by_t.get(t)
        if not acts:
            acc += 1
        else:
            lo = max(0, t - cfg.WIN_L + 1)
            idx = np.arange(lo, t + 1)
            d = (pcur[idx] >= tau).astype(int)
            R = cfg.W_M * pcur[idx] * (d == 0) + cfg.W_F * (1 - pcur[idx]) * (d == 1)
            decay = np.exp(-np.abs(idx - t) / cfg.VARSIGMA)
            cand = []
            for a in acts:
                q = decay * max(a["edc"], 0.0) / wmax
                delta = float((R * surv[idx] * q).sum())
                cand.append((delta, delta - st["mu"] * a["kappa"], a, q))
            u = max(c[0] for c in cand)
            best = max(cand, key=lambda c: c[1])
            if u <= st["lam"]:
                acc += 1
            elif best[0] > st["mu"] * best[2]["kappa"]:
                esc += 1
                pcur[t] = best[2]["pv"]
                surv[idx] *= (1 - best[3])
                cost = best[2]["kappa"]
                st["n_exec"] += 1
            else:
                dfr += 1
        st["mu"] = max(0.0, st["mu"] + cfg.ETA_MU * (cost - cfg.BUDGET_B))
    # delayed audit of events (lambda controller)
    yhat = (pcur >= tau_v).astype(int)
    g = np.concatenate([[0], gt_seg.astype(int), [0]])
    starts = np.where((g[1:] == 1) & (g[:-1] == 0))[0]
    ends = np.where((g[1:] == 0) & (g[:-1] == 1))[0]
    for s, e in zip(starts, ends):
        if rng.rand() < cfg.AUDIT_RATE:
            M = int(yhat[s:e].sum() == 0)
            st["lam"] = float(np.clip(st["lam"] + cfg.ETA_LAM * (cfg.ALPHA - M), cfg.LAM_LO, cfg.LAM_HI))
            st["audited"] += 1; st["missed"] += M
    st["acc"] += acc; st["esc"] += esc; st["dfr"] += dfr
    return pcur


def _expand(sc, L):
    e = np.repeat(sc, cfg.REPEAT)
    return e[:L] if len(e) >= L else np.pad(e, (0, L - len(e)), mode="edge")


def frame_metrics(dump, vis, scores):
    """pooled frame-level (AP, AUC) -- AP is the main XD-Violence metric."""
    pred = np.concatenate([_expand(scores[v], len(dump[v]["gt_frames"])) for v in vis])
    gt = np.concatenate([dump[v]["gt_frames"] for v in vis])
    return float(average_precision_score(gt, pred)), float(roc_auc_score(gt, pred))


def eval_phase(args):
    cfg.NFOLD = args.nfold
    seed_all(cfg.SEED)
    dump = torch.load(cfg.DUMP_PATH, weights_only=False)
    if args.base_scores:      # Tier 1 = dense Qwen probe fused with VadCLIP (made by xd_stage3, --phase fuse)
        fz = torch.load(args.base_scores, weights_only=False)
        for v, s in fz["scores"].items():
            dump[v]["score"] = np.asarray(s, np.float32)
        print(f"Tier-1 base score = fused score from {args.base_scores} (probe={fz.get('probe')}, a={fz['a']}, gamma={fz['gamma']})")
    vis_all = [i for i, v in enumerate(dump) if os.path.exists(os.path.join(cfg.CACHE_DIR, v["stem"] + ".pt"))]
    if len(vis_all) < 4:
        print("Need cached videos first: run --phase cache"); return
    print(f"videos with cache: {len(vis_all)}")

    # ---- folds over videos, stratified normal / anomalous ----
    rng = np.random.RandomState(cfg.SEED)
    fold_of = {}
    for grp in ([i for i in vis_all if dump[i]["gt_seg"].sum() == 0], [i for i in vis_all if dump[i]["gt_seg"].sum() > 0]):
        grp = list(rng.permutation(grp))
        for k, i in enumerate(grp):
            fold_of[i] = k % cfg.NFOLD

    methods = ["base_raw", "base_cal", "verify_all_logged", "conf_trigger", "ours", "ours_topk", "unc_topk"]
    final = {m: {} for m in methods}
    stats = dict(acc=0, esc=0, dfr=0, n_exec=0, audited=0, missed=0)
    gonogo = []
    budget_rows = []
    taus = {}
    vdiag = []
    logged_t = {}
    audit_rng = np.random.RandomState(cfg.SEED + 7)

    for f in range(cfg.NFOLD):
        tr_v = [i for i in vis_all if fold_of[i] != f]
        ev_v = [i for i in vis_all if fold_of[i] == f]
        # ---- Cal and tau on training videos (all segments) ----
        r_tr = np.concatenate([dump[i]["score"] for i in tr_v]); y_tr = np.concatenate([dump[i]["gt_seg"] for i in tr_v])
        cal = fit_platt(r_tr, y_tr)
        tau = best_tau(cal(r_tr), y_tr); tau_v = tau
        taus[f] = tau
        print(f"\n[fold {f}] train videos {len(tr_v)} | eval videos {len(ev_v)} | tau={tau:.2f}")

        S_tr = load_samples(dump, tr_v); S_ev = load_samples(dump, ev_v)
        if len(S_tr) < 50 or len(S_ev) == 0:
            print("  too few logged samples in this fold, skipping learning (scores = base)"); 
            for i in ev_v:
                for m in methods:
                    final[m][i] = dump[i]["score"] if m == "base_raw" else cal(dump[i]["score"])
            continue
        T_tr = to_tensors(S_tr, dump, cal); T_ev = to_tensors(S_ev, dump, cal)

        # ---- Psi: out-of-fold predictions on train samples (labels for G), then final Psi ----
        half = {v: k % 2 for k, v in enumerate(rng.permutation(tr_v))}
        grp = np.array([half[v] for v in T_tr["vi"]])
        pv_oof = np.zeros(T_tr["N"])
        for h in (0, 1):
            a_idx, b_idx = np.where(grp != h)[0], np.where(grp == h)[0]
            if len(a_idx) == 0 or len(b_idx) == 0:
                continue
            pv_oof[b_idx] = (psi_prob_lr(fit_psi_lr(sub(T_tr, a_idx)), sub(T_tr, b_idx)) if args.psi == "lr"
                             else psi_prob(fit_psi(sub(T_tr, a_idx), seed=h), sub(T_tr, b_idx)))
        psi = fit_psi_lr(T_tr) if args.psi == "lr" else fit_psi(T_tr, seed=11)
        lab = outcome_labels(T_tr["p"], pv_oof, T_tr["y"].numpy(), tau, tau_v)
        print(f"  train outcomes  repair={np.mean(lab==0):.3f} damage={np.mean(lab==1):.3f} neither={np.mean(lab==2):.3f}")
        G = fit_corr_lr(T_tr, lab) if args.corr == "lr" else fit_corr(T_tr, lab, seed=5)

        # ---- eval-fold estimates ----
        pv_ev = psi_prob_lr(psi, T_ev) if args.psi == "lr" else psi_prob(psi, T_ev); P = corr_probs_lr(G, T_ev) if args.corr == "lr" else corr_probs(G, T_ev)
        d_ev = (T_ev["p"] >= tau).astype(int)
        vdiag.append((T_ev["y"].numpy().astype(int), np.asarray(T_ev["p"]), np.asarray(pv_ev)))
        wrep = np.where(d_ev == 0, cfg.W_M, cfg.W_F); wdmg = np.where(d_ev == 0, cfg.W_F, cfg.W_M)
        edc = wrep * P[:, 0] - wdmg * P[:, 1]
        y_ev = T_ev["y"].numpy().astype(int)
        actual = (((pv_ev >= tau_v).astype(int) == y_ev).astype(int) - (d_ev == y_ev).astype(int))
        unc = 1 - np.abs(2 * T_ev["p"] - 1)
        top = max(1, int(0.2 * len(actual)))
        gonogo.append(dict(
            ours=float(actual[np.argsort(-edc)[:top]].mean()),
            uncertainty=float(actual[np.argsort(-unc)[:top]].mean()),
            random=float(actual.mean())))
        rep_ = {}                                           # budget table: repair / damage / net per verified pair
        rnd_order = np.random.RandomState(cfg.SEED + 99 + f).permutation(len(actual))
        for frac in (0.05, 0.10, 0.20, 0.30, 0.50, 1.00):
            k_ = max(1, int(frac * len(actual)))
            rk_e = np.argsort(np.argsort(-edc)); rk_u = np.argsort(np.argsort(-unc))
            combo_order = np.argsort(rk_e + rk_u, kind="stable")                  # average of the two ranks
            for key, order_ in (("ours", np.argsort(-edc)), ("uncertainty", np.argsort(-unc)),
                                ("combo", combo_order), ("random", rnd_order)):
                sel_ = actual[order_[:k_]]
                rep_[(frac, key)] = (float((sel_ > 0).mean()), float((sel_ < 0).mean()), float(sel_.mean()))
        budget_rows.append(rep_)

        acts_by = {}
        for i in range(T_ev["N"]):
            acts_by.setdefault((int(T_ev["vi"][i]), int(T_ev["t"][i])), []).append(
                dict(edc=float(edc[i]), pv=float(pv_ev[i]), kappa=kappa(int(T_ev["op"][i])), i=i))

        for (vv_, tt_) in acts_by:
            logged_t.setdefault(vv_, set()).add(tt_)
        # ---- per-video replay ----
        st = dict(mu=cfg.MU0, lam=cfg.LAM0, acc=0, esc=0, dfr=0, n_exec=0, audited=0, missed=0)
        order = list(rng.permutation(ev_v))
        for vi in order:
            v = dump[vi]; n = v["n"]
            p0 = cal(v["score"])
            by_t = {t: a for (vv, t), a in acts_by.items() if vv == vi}
            final["base_raw"][vi] = v["score"]
            final["base_cal"][vi] = p0
            final["ours"][vi] = run_policy(n, p0, by_t, v["gt_seg"], tau, tau_v, st, audit_rng)
            va = p0.copy()
            for t, a in by_t.items():
                va[t] = float(np.mean([x["pv"] for x in a]))
            final["verify_all_logged"][vi] = va
        for kx in stats:
            stats[kx] += st[kx]

        # ---- JEV-v2: budgeted correction. Verify the top-q fraction of logged segments (best action per segment)
        #      ranked by correctability (EDC, or EDC+uncertainty rank average); same budget for the uncertainty baseline.
        seg_best = {}
        for i in range(T_ev["N"]):
            key = (int(T_ev["vi"][i]), int(T_ev["t"][i]))
            if key not in seg_best or edc[i] > edc[seg_best[key]]:
                seg_best[key] = i
        keys = list(seg_best)
        idxs = np.array([seg_best[k] for k in keys])
        e_ = edc[idxs]; u_ = unc[idxs]
        sc_ = e_ if args.topscore == "edc" else -(np.argsort(np.argsort(-e_)) + np.argsort(np.argsort(-u_)))
        kq = max(1, int(args.topk * len(keys)))
        pick_e = set(np.argsort(-sc_, kind="stable")[:kq].tolist())
        pick_u = set(np.argsort(-u_, kind="stable")[:kq].tolist())
        for vi in ev_v:
            for nm, pick in (("ours_topk", pick_e), ("unc_topk", pick_u)):
                c = cal(dump[vi]["score"]).copy()
                for j, (vv, t) in enumerate(keys):
                    if vv == vi and j in pick:
                        c[t] = float(pv_ev[idxs[j]])
                final[nm][vi] = c
        print(f"  fold {f}: top-{args.topk:.0%} budget = {kq} segments verified ({args.topscore})")

        # conf-trigger baseline with the SAME number of escalations as ours in this fold
        cand = [(abs(cal(np.array([dump[vi]["score"][t]]))[0] - tau), vi, t) for (vi, t) in acts_by]
        cand.sort()
        chosen = set((vi, t) for _, vi, t in cand[:max(st["n_exec"], 1)])
        for vi in ev_v:
            c = cal(dump[vi]["score"]).copy()
            for (vv, t) in chosen:
                if vv == vi:
                    c[t] = acts_by[(vv, t)][rng.randint(len(acts_by[(vv, t)]))]["pv"]
            final["conf_trigger"][vi] = c
        print(f"  fold {f}: escalated {st['n_exec']} | accept/escalate/defer = {st['acc']}/{st['esc']}/{st['dfr']} "
              f"| lambda={st['lam']:.3f} mu={st['mu']:.3f} | audited events {st['audited']} missed {st['missed']}")

    # ---- results ----
    vis = [i for i in vis_all if all(i in final[m] for m in methods)]
    res = {m: frame_metrics(dump, vis, final[m]) for m in methods}            # (AP, AUC)
    # per-fold mean: each fold uses its own calibration map, so pooling folds can lower the metric by itself
    pf = {m: [frame_metrics(dump, [i for i in vis if fold_of[i] == f], final[m]) for f in range(cfg.NFOLD)] for m in methods}
    res_fold = {m: (float(np.mean([x[0] for x in pf[m]])), float(np.mean([x[1] for x in pf[m]]))) for m in methods}
    print("\n============ XD-Violence frame-level AP / AUC (cross-fitted, offline replay) ============")
    names = {"base_raw": "VadCLIP base (raw score)", "base_cal": "VadCLIP base (calibrated)",
             "verify_all_logged": "Verify ALL logged segs (mean over actions)",
             "conf_trigger": "Confidence-trigger baseline (same #escalations)",
             "ours": "JEV-VAD: correctability + HEDC + RCSV",
             "ours_topk": "JEV-v2: budgeted top-q by correctability", "unc_topk": "Budgeted top-q by uncertainty (same budget)"}
    print(f"  {'method':<52s} {'AP pool':>8s} {'AP fold':>8s} {'AUC pool':>9s} {'AUC fold':>9s}")
    for m in methods:
        print(f"  {names[m]:<52s} {res[m][0]:8.4f} {res_fold[m][0]:8.4f} {res[m][1]:9.4f} {res_fold[m][1]:9.4f}")
    if gonogo:
        print("\n[go/no-go] mean ACTUAL net correctability delta of the top-20% logged (segment, action) pairs:")
        for key in ("ours", "uncertainty", "random"):
            print(f"  ranked by {('G_theta EDC' if key=='ours' else key):<14s}: {np.mean([g[key] for g in gonogo]):+.4f}")
        print("  -> if 'G_theta EDC' is not clearly above 'uncertainty', the correctability idea is not yet justified.")
    # ---- verifier quality: is Psi (Qwen-based) better than the base on the logged (segment, action) pairs? ----
    if vdiag:
        yv = np.concatenate([x[0] for x in vdiag]); pb = np.concatenate([x[1] for x in vdiag]); pq = np.concatenate([x[2] for x in vdiag])
        if len(set(yv.tolist())) > 1:
            print("\n[verifier quality] segment AUC on logged pairs (pooled over folds): base %.4f | Psi (verifier) %.4f | average %.4f"
                  % (roc_auc_score(yv, pb), roc_auc_score(yv, pq), roc_auc_score(yv, 0.5 * pb + 0.5 * pq)))
    # ---- event-level: how many real anomaly events are missed (no alarm inside the event) ----
    print("\n[event-level] missed real events (no alarm inside the event) and false-alarm normal videos, fold tau")
    print(f"  {'method':<52s} {'missed':>7s} {'events':>7s} {'miss%':>7s} {'FA-vid%':>8s}")
    ev_res = {}
    for m in dn_ev if False else ["base_cal", "verify_all_logged", "conf_trigger", "ours", "ours_topk", "unc_topk"]:
        miss = tot = fa = nv = 0
        for i in vis:
            f_ = fold_of[i]
            if f_ not in taus:
                continue
            h = (final[m][i] >= taus[f_]).astype(int)
            g = np.concatenate([[0], dump[i]["gt_seg"].astype(int), [0]])
            st_ = np.where((g[1:] == 1) & (g[:-1] == 0))[0]; en_ = np.where((g[1:] == 0) & (g[:-1] == 1))[0]
            for s_, e_ in zip(st_, en_):
                tot += 1; miss += int(h[s_:e_].sum() == 0)
            if dump[i]["gt_seg"].sum() == 0:
                nv += 1; fa += int(h.sum() > 0)
        ev_res[m] = (miss, tot, fa, nv)
        print(f"  {m:<52s} {miss:7d} {tot:7d} {100*miss/max(tot,1):7.1f} {100*fa/max(nv,1):8.1f}")
    # ---- same, but ONLY on logged segments (where Qwen could act) ----
    print("\n[decision metrics, LOGGED segments only] threshold tau from the training folds (mean over folds)")
    print(f"  {'method':<52s} {'F1':>7s} {'prec':>7s} {'recall':>7s} {'errors':>8s}  (n logged = segs)")
    dn2 = {"base_cal": "VadCLIP base (calibrated)", "verify_all_logged": "Verify ALL logged segs",
           "conf_trigger": "Confidence-trigger baseline", "ours": "JEV-VAD: correctability + HEDC + RCSV",
           "ours_topk": "JEV-v2: budgeted top-q by correctability", "unc_topk": "Budgeted top-q by uncertainty (same budget)"}
    dec_log = {}
    for m in dn2:
        rows = []; nseg = 0
        for f_ in range(cfg.NFOLD):
            if f_ not in taus:
                continue
            sel = [i for i in vis if fold_of[i] == f_ and i in logged_t]
            if not sel:
                continue
            ts_ = [np.array(sorted(logged_t[i])) for i in sel]
            yy = np.concatenate([dump[i]["gt_seg"][t].astype(int) for i, t in zip(sel, ts_)])
            hh = np.concatenate([(final[m][i][t] >= taus[f_]).astype(int) for i, t in zip(sel, ts_)])
            tp = int(((hh == 1) & (yy == 1)).sum()); fp = int(((hh == 1) & (yy == 0)).sum()); fn_ = int(((hh == 0) & (yy == 1)).sum())
            pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn_, 1)
            rows.append((2 * pr * rc / max(pr + rc, 1e-9), pr, rc, fp + fn_)); nseg += len(yy)
        if rows:
            mm = np.mean(rows, 0); dec_log[m] = [float(x) for x in mm] + [nseg]
            print(f"  {dn2[m]:<52s} {mm[0]:7.4f} {mm[1]:7.4f} {mm[2]:7.4f} {mm[3]:8.0f}  ({nseg})")
    # ---- decision-level metrics at the fold threshold tau (chosen on the training folds; base is tuned for F1 too) ----
    dec = {}
    print("\n[decision metrics] segment-level, threshold tau from the training folds (mean over folds)")
    print(f"  {'method':<52s} {'F1':>7s} {'prec':>7s} {'recall':>7s} {'errors':>8s}")
    dnames = {"base_cal": "VadCLIP base (calibrated)", "verify_all_logged": "Verify ALL logged segs",
              "conf_trigger": "Confidence-trigger baseline", "ours": "JEV-VAD: correctability + HEDC + RCSV",
             "ours_topk": "JEV-v2: budgeted top-q by correctability", "unc_topk": "Budgeted top-q by uncertainty (same budget)"}
    for m in dnames:
        rows = []
        for f_ in range(cfg.NFOLD):
            if f_ not in taus:
                continue
            sel = [i for i in vis if fold_of[i] == f_]
            if not sel:
                continue
            yy = np.concatenate([dump[i]["gt_seg"] for i in sel]).astype(int)
            hh = np.concatenate([(final[m][i] >= taus[f_]).astype(int) for i in sel])
            tp = int(((hh == 1) & (yy == 1)).sum()); fp = int(((hh == 1) & (yy == 0)).sum()); fn_ = int(((hh == 0) & (yy == 1)).sum())
            pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn_, 1)
            rows.append((2 * pr * rc / max(pr + rc, 1e-9), pr, rc, fp + fn_))
        if rows:
            mm = np.mean(rows, 0)
            dec[m] = [float(x) for x in mm]
            print(f"  {dnames[m]:<52s} {mm[0]:7.4f} {mm[1]:7.4f} {mm[2]:7.4f} {mm[3]:8.0f}")
    if budget_rows:
        print("\n[decision report] verified (segment, action) pairs: REPAIRED (base wrong -> right), DAMAGED (base right -> wrong), NET = repaired - damaged")
        print(f"  {'budget':>7s} | {'ranked by':<12s} {'repaired':>9s} {'damaged':>9s} {'NET':>8s}")
        table = {}
        for frac in (0.05, 0.10, 0.20, 0.30, 0.50, 1.00):
            for key in ("ours", "uncertainty", "combo", "random"):
                vals = np.mean([r[(frac, key)] for r in budget_rows], 0)
                table[f"{frac}_{key}"] = [float(x) for x in vals]
                nm = "G_theta EDC" if key == "ours" else ("EDC+uncert." if key == "combo" else key)
                print(f"  {int(frac*100):6d}% | {nm:<12s} {vals[0]:9.3f} {vals[1]:9.3f} {vals[2]:+8.3f}")
    else:
        table = {}
    print(f"\nescalations={stats['n_exec']} accept/escalate/defer={stats['acc']}/{stats['esc']}/{stats['dfr']} "
          f"audited={stats['audited']} missed={stats['missed']}")
    with open(cfg.RESULT_PATH, "w") as fh:
        json.dump(dict(ap_auc_pooled=res, ap_auc_per_fold_mean=res_fold, gonogo=gonogo, budget_table=table, decision_metrics=dec, decision_logged=dec_log, event_level={k:list(v) for k,v in ev_res.items()}, stats=stats, n_videos=len(vis),
                       base_scores=args.base_scores), fh, indent=2)
    print("saved ->", cfg.RESULT_PATH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="eval", choices=["cache", "eval"])
    ap.add_argument("--corr", default="mlp", choices=["mlp", "lr"], help="correctability model: mlp (original) or lr (small regularised logistic regression)")
    ap.add_argument("--max_videos", type=int, default=0)
    ap.add_argument("--psi", default="mlp", choices=["mlp", "lr"], help="verifier model: mlp (with 512-d video feature) or lr (small regularised logistic regression)")
    ap.add_argument("--nfold", type=int, default=2, help="cross-fitting folds (more folds = more data to learn Psi and G)")
    ap.add_argument("--topk", type=float, default=0.10, help="JEV-v2: fraction of logged segments to verify")
    ap.add_argument("--topscore", default="combo", choices=["edc", "combo"], help="JEV-v2 ranking score")
    ap.add_argument("--sigma_scale", type=float, default=1.0, help="scale segment-selection rates (compute vs coverage)")
    ap.add_argument("--shard", type=int, default=0, help="this process handles videos with index %% nshard == shard")
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--base_scores", default="", help="path of fused Tier-1 scores from file 3: outputs_xd/xd_stage3_fused_scores_9f.pt (--phase eval only)")
    args = ap.parse_args()
    if args.phase == "cache":
        cache_phase(args)
    else:
        eval_phase(args)


if __name__ == "__main__":
    main()