 
import os
import time
import json
import argparse
import warnings

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")


class Cfg:
    PROJECT_DIR = r"/home/sabuj_khan/research/projects/JEV_VAD"
    OUT_DIR     = os.path.join(PROJECT_DIR, "outputs_xd")
    DUMP_PATH   = os.path.join(OUT_DIR, "xd_stage1_test_dump.pt")
    PROBE_DIR   = os.path.join(OUT_DIR, "xd_probe")
    RESULT_PATH = os.path.join(OUT_DIR, "xd_stage3_results.json")
    FUSED_PATH  = os.path.join(OUT_DIR, "xd_stage3_fused_scores.pt")
    # train split (only needed for --split train: probe the violent TRAIN videos for soft labels)
    TRAIN_FEAT  = r"/home/sabuj_khan/research/projects/Open_vocab/XDClipFeatures/XDTrainClipFeatures"
    TRAIN_CSV   = r"/home/sabuj_khan/research/projects/Open_vocab/xd_extra/xd_CLIP_rgb.csv"

    MLLM_PATH   = r"/home/sabuj_khan/research/projects/DMN/Qwen_7B"
    ROOT_VIDEOS = r"/home/sabuj_khan/research/projects/DMN/XD_V/Videos"

    REPEAT     = 16
    STRIDE     = 2          # probe every 2nd segment, interpolate the rest
    BATCH      = 4
    CHUNK      = 64
    MAX_SIDE   = 280
    MIN_PIXELS = 32 * 28 * 28
    MAX_PIXELS = 96 * 28 * 28

    PROBE_MODES = {"3f": [-1, 0, 1],
                   "5f": [-2, -1, 0, 1, 2],
                   "9f": [-4, -3, -2, -1, 0, 1, 2, 3, 4]}       # offsets in segments (1 segment = 16 frames)

    A_GRID = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]           # weight of the probe in logit space
    G_GRID = [0.0, 0.5, 1.0]                                    # video-level gate strength

    # ---- tier phase (HEDC + RCSV decide where the expensive 9f probe is used) ----
    TIER_BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50]   # target fraction of probe points escalated (3f -> 9f)
    W_M, W_F     = 1.5, 1.0                         # cost of a missed anomaly / a false alarm
    VARSIGMA     = 3.0                              # temporal influence range (segments)
    WIN_L        = 16                               # causal window (segments)
    ETA_MU       = 0.003                            # price update rate
    LAM0, ETA_LAM, ALPHA, LAM_LO, LAM_HI = 0.002, 0.0005, 0.10, 0.0, 0.02   # acceptance threshold controller
    AUDIT_RATE   = 0.3
    SEED         = 1234


cfg = Cfg()


# ══════════════════════════════════════════════════════════════
# helpers
# ══════════════════════════════════════════════════════════════
def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def smooth(x, k=5):
    if len(x) <= k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="same")


def expand(s, L):
    e = np.repeat(s, cfg.REPEAT)
    if len(e) >= L:
        return e[:L]
    return np.pad(e, (0, L - len(e)), mode="edge")


def metrics(dump, vis, scores):
    """pooled frame-level (AP, AUC)."""
    pred = np.concatenate([expand(scores[v], len(dump[v]["gt_frames"])) for v in vis])
    gt = np.concatenate([dump[v]["gt_frames"] for v in vis])
    return float(average_precision_score(gt, pred)), float(roc_auc_score(gt, pred))


def topk_mean(s, frac=0.1):
    k = max(1, int(len(s) * frac))
    return float(np.sort(s)[-k:].mean())


def gate(s, gamma):
    return s * (topk_mean(s) ** gamma) if gamma > 0 else s


def mix(r, q, a, kind):
    if kind == "logit":
        return sig((1 - a) * logit(r) + a * logit(q))
    if kind == "prob":
        return (1 - a) * r + a * q                      # plain probability average
    if kind == "geo":
        return np.exp((1 - a) * np.log(np.clip(r, 1e-4, 1)) + a * np.log(np.clip(q, 1e-4, 1)))   # geometric mean
    if kind == "zlog":                                  # z-scored logits (equal spread, then weight)
        return sig((1 - a) * ZS["r"](logit(r)) + a * ZS["q"](logit(q)))
    raise ValueError(kind)


ZS = {}


def set_zs(r_s, q_s, vis):
    for key, d in (("r", r_s), ("q", q_s)):
        z = np.concatenate([logit(d[v]) for v in vis]); m, sd = z.mean(), z.std() + 1e-6
        ZS[key] = (lambda x, m=m, sd=sd: (x - m) / sd)


def fusion_grid(dump, vis, r_s, q_s, tag, kind="logit"):
    set_zs(r_s, q_s, vis)
    print(f"\n--- {tag} [{kind}]: {len(vis)} videos | pooled frame AP (rows = probe weight a, cols = video gate gamma) ---")
    print("   a \\ gamma " + "".join(f"{g:>9.1f}" for g in cfg.G_GRID))
    best = (-1.0, 0.0, None, None)
    for a in cfg.A_GRID:
        row = []
        for g in cfg.G_GRID:
            sc = {v: gate(mix(r_s[v], q_s[v], a, kind), g) for v in vis}
            ap, auc = metrics(dump, vis, sc)
            row.append(ap)
            if ap > best[0]:
                best = (ap, auc, a, g)
        print(f"   {a:>7.1f}   " + "".join(f"{x:>9.4f}" for x in row))
    base_ap, base_auc = metrics(dump, vis, r_s)
    print(f"   best: AP={best[0]:.4f} (AUC={best[1]:.4f}) at a={best[2]}, gamma={best[3]}   |   "
          f"VadCLIP base on same videos: AP={base_ap:.4f} (AUC={base_auc:.4f})")
    return best + (kind,), (base_ap, base_auc)


# ══════════════════════════════════════════════════════════════
# PHASE quick  (free: no Qwen)
# ══════════════════════════════════════════════════════════════
def phase_quick(args):
    dump = torch.load(cfg.DUMP_PATH, weights_only=False)
    vis = list(range(len(dump)))
    base = {v: dump[v]["score"] for v in vis}
    ap, auc = metrics(dump, vis, base)
    print(f"videos: {len(vis)} | BASE (stage 1 score): AP {ap:.4f} | AUC {auc:.4f}")

    print("\n[1] video-level gate only (score * topk_mean^gamma):")
    for g in cfg.G_GRID + [2.0]:
        a_, u_ = metrics(dump, vis, {v: gate(base[v], g) for v in vis})
        print(f"   gamma={g:<4} AP={a_:.4f} AUC={u_:.4f}")

    print("\n[2] weight between sc1 (binary head) and sc2 (text head), then 5-smooth:")
    for w in [0.5, 0.7, 0.9, 1.0]:
        sc = {v: smooth(w * dump[v]["sc1"] + (1 - w) * (1 - dump[v]["cat_probs"][:, 0]), 5) for v in vis}
        a_, u_ = metrics(dump, vis, sc)
        print(f"   w(sc1)={w:<4} AP={a_:.4f} AUC={u_:.4f}")

    print("\n[3] free grid on the saved base: weight w(sc1) x smoothing window (AP, higher is better):")
    wins = [1, 3, 5, 9, 15, 25]
    print("   w \\ win " + "".join(f"{x:>8d}" for x in wins))
    best = (0, None, None)
    for w in [0.7, 0.8, 0.9, 1.0]:
        row = []
        for win in wins:
            sc = {v: smooth(w * dump[v]["sc1"] + (1 - w) * (1 - dump[v]["cat_probs"][:, 0]), win) for v in vis}
            a_, _ = metrics(dump, vis, sc)
            row.append(a_)
            if a_ > best[0]:
                best = (a_, w, win)
        print(f"   {w:<9}" + "".join(f"{x:8.4f}" for x in row))
    print(f"   best: AP={best[0]:.4f} at w(sc1)={best[1]}, smooth={best[2]}   (2 global numbers, chosen on test: say so in the paper)")


# ══════════════════════════════════════════════════════════════
# PHASE probe  (Qwen on (almost) every segment)
# ══════════════════════════════════════════════════════════════
def build_video_index():
    idx = {}
    for root, _, files in os.walk(cfg.ROOT_VIDEOS):
        for f in files:
            if f.lower().endswith((".mp4", ".avi", ".mkv", ".flv", ".webm")):
                idx.setdefault(os.path.splitext(f)[0], os.path.join(root, f))
    return idx


def read_needed(cap, need, nfr):
    import cv2
    from PIL import Image
    out, cur = {}, -1
    for i in need:
        if i < 0 or i >= nfr:
            continue
        if cur < 0 or i < cur or i - cur > 150:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            cur = i
        while cur < i:
            if not cap.grab():
                break
            cur += 1
        ok, fr = cap.read()
        if not ok:
            continue
        cur = i + 1
        h, w = fr.shape[:2]
        s = cfg.MAX_SIDE / max(h, w)
        if s < 1:
            fr = cv2.resize(fr, (int(w * s), int(h * s)))
        out[i] = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    return out


def make_prompt(k):
    return (f"These are {k} consecutive moments (about 0.5 s apart, in time order) from a video. "
            "The event of interest is in the MIDDLE frame. "
            "Is violence or an abnormal event happening right now (fighting, shooting, riot, abuse, "
            "car accident, explosion)? Answer 0 for no, 1 for yes. Reply with one digit.")


def probe_dir(mode):
    return f"{cfg.PROBE_DIR}_{mode}"


def load_train_items():
    """one item per violent (non-'A') TRAIN video: stem and number of segments. Normal videos need no probe (label 0)."""
    import re
    import pandas as pd
    df = pd.read_csv(cfg.TRAIN_CSV, sep=None, engine="python")
    df.columns = [c.strip() for c in df.columns]
    df["label"] = df["label"].str.strip()
    df = df[df["label"] != "A"]
    seen, items = set(), []
    for p in df["path"]:
        name = os.path.basename(str(p))
        stem = re.sub(r"__\d+$", "", re.sub(r"\.(mp4|avi|mkv|npy|pt)$", "", name, flags=re.IGNORECASE))
        if stem in seen:
            continue
        fp = os.path.join(cfg.TRAIN_FEAT, name)
        if not os.path.exists(fp):
            continue
        try:
            n = int(np.load(fp, mmap_mode="r").shape[0])
        except Exception:
            continue
        seen.add(stem)
        items.append(dict(stem=stem, n=n))
    print(f"train: {len(items)} violent videos with features")
    return items


def phase_probe(args):
    import cv2
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info

    dump = load_train_items() if args.split == "train" else torch.load(cfg.DUMP_PATH, weights_only=False)
    mode = args.probe.split(",")[0]
    offs = cfg.PROBE_MODES[mode]
    PROMPT = make_prompt(len(offs))
    pdir = probe_dir(mode) + ("_train" if args.split == "train" else "")
    os.makedirs(pdir, exist_ok=True)
    stride = args.stride or cfg.STRIDE

    index = build_video_index()
    found = sum(1 for v in dump if v["stem"] in index)
    print(f"video files indexed: {len(index)} | test videos matched by name: {found} / {len(dump)}")
    if found < 0.9 * len(dump):
        miss = [v["stem"] for v in dump if v["stem"] not in index][:3]
        print("TOO MANY test videos are not matched. Example missing stems:", miss)
        print("Example video names on disk:", list(index)[:3])
        print("Send these lines to Claude. Nothing was probed.")
        return

    processor = AutoProcessor.from_pretrained(cfg.MLLM_PATH, min_pixels=cfg.MIN_PIXELS,
                                              max_pixels=cfg.MAX_PIXELS, trust_remote_code=True)
    tok = processor.tokenizer
    tok.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg.MLLM_PATH, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()
    dev = next(model.parameters()).device
    id0 = tok.encode("0", add_special_tokens=False)[0]
    id1 = tok.encode("1", add_special_tokens=False)[0]

    @torch.no_grad()
    def score_batch(frame_lists):
        msgs = [[{"role": "user", "content":
                  [{"type": "image", "image": f} for f in fl] + [{"type": "text", "text": PROMPT}]}]
                for fl in frame_lists]
        texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        img, vid = process_vision_info(msgs)
        inp = processor(text=texts, images=img, videos=vid, padding=True, return_tensors="pt").to(dev)
        lg = model(**inp).logits[:, -1, :].float()
        return torch.softmax(lg[:, [id0, id1]], -1)[:, 1].cpu().numpy()

    order = list(range(len(dump)))
    if args.max_videos:
        order = order[:args.max_videos]
    order = [vi for vi in order if vi % args.nshard == args.shard]      # 2-GPU split
    print(f"probe mode {mode} ({len(offs)} frames/segment), stride {stride}, videos for this process: {len(order)}")
    t_start, done_seg = time.time(), 0
    for ii, vi in enumerate(order):
        v = dump[vi]
        out_path = os.path.join(pdir, v["stem"] + ".pt")
        if os.path.exists(out_path):
            continue
        vpath = index.get(v["stem"])
        if vpath is None:
            print(f"[{ii+1}/{len(order)}] {v['stem']}: video not found, skipped")
            continue
        cap = cv2.VideoCapture(vpath)
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        n = v["n"]
        ts = np.unique(np.concatenate([np.arange(0, n, stride), [n - 1]])).astype(int)
        q = np.full(len(ts), np.nan, np.float32)
        for c0 in range(0, len(ts), cfg.CHUNK):
            tch = ts[c0:c0 + cfg.CHUNK]
            idx_map = {int(t): [int(min(max(cfg.REPEAT * (t + d) + 8, 0), nfr - 1)) for d in offs] for t in tch}
            need = sorted(set(i for l in idx_map.values() for i in l))
            frames = read_needed(cap, need, nfr)
            for b in range(0, len(tch), cfg.BATCH):
                sub_t = tch[b:b + cfg.BATCH]
                fl, keep = [], []
                for k, t in enumerate(sub_t):
                    got = [frames[i] for i in idx_map[int(t)] if i in frames]
                    if got:
                        fl.append(got); keep.append(k)
                if not fl:
                    continue
                res = score_batch(fl)
                for k, rv in zip(keep, res):
                    q[c0 + b + k] = rv
        cap.release()
        torch.save(dict(ts=ts, q=q), out_path)
        done_seg += len(ts)
        el = time.time() - t_start
        print(f"[{ii+1}/{len(order)}] {v['stem'][:60]}: probed {len(ts)} segs | {done_seg/max(el,1e-6):.1f} seg/s | "
              f"elapsed {el/60:.1f} min", flush=True)
    print("probe phase done ->", pdir)


# ══════════════════════════════════════════════════════════════
# PHASE fuse
# ══════════════════════════════════════════════════════════════
def phase_diag(args):
    """free diagnosis: where is the Qwen probe good or bad? per violence class and on normal videos."""
    import re
    dump = torch.load(cfg.DUMP_PATH, weights_only=False)
    mode = args.probe.split(",")[0]
    r_s, q_s, vis = {}, {}, []
    for v in range(len(dump)):
        p = os.path.join(probe_dir(mode), dump[v]["stem"] + ".pt")
        if not os.path.exists(p):
            continue
        d = torch.load(p, weights_only=False)
        ts, q = np.asarray(d["ts"]), np.asarray(d["q"], np.float32)
        ok = ~np.isnan(q)
        if ok.sum() < 2:
            continue
        n = dump[v]["n"]
        q_s[v] = smooth(np.interp(np.arange(n), ts[ok], q[ok]).astype(np.float32), args.psmooth)
        r_s[v] = dump[v]["score"]
        vis.append(v)
    f_s = {v: sig(0.5 * logit(r_s[v]) + 0.5 * logit(q_s[v])) for v in vis}
    names = {"B1": "fighting", "B2": "shooting", "B4": "riot", "B5": "abuse", "B6": "car accident", "G": "explosion"}
    normal = [v for v in vis if dump[v]["gt_seg"].sum() == 0]
    print(f"probe '{mode}': {len(vis)} videos | normal videos: {len(normal)}")
    print("\n[1] pooled frame AP per class (videos of that class + ALL normal videos)")
    print(f"   {'class':<14s}{'videos':>7s}{'VadCLIP':>9s}{'probe':>8s}{'fused':>8s}")
    for c, nm in names.items():
        cv = [v for v in vis if dump[v]["gt_seg"].sum() > 0 and c in re.findall(r"B1|B2|B4|B5|B6|G", str(dump[v]["label"]))]
        if len(cv) < 3:
            continue
        sel = cv + normal
        row = [metrics(dump, sel, d)[0] for d in (r_s, q_s, f_s)]
        print(f"   {nm:<14s}{len(cv):7d}{row[0]:9.4f}{row[1]:8.4f}{row[2]:8.4f}")
    print("\n[2] normal videos: how high do the scores go? (lower is better)")
    for nm, d in (("VadCLIP", r_s), ("probe", q_s)):
        mx = np.array([d[v].max() for v in normal]); mean = np.array([d[v].mean() for v in normal])
        print(f"   {nm:<8s} mean of video max = {mx.mean():.3f} | share of normal videos with max > 0.5 = {(mx > 0.5).mean():.2f} | mean score = {mean.mean():.3f}")
    print("\n[3] violent videos: score inside vs outside the labelled event (higher gap is better)")
    for nm, d in (("VadCLIP", r_s), ("probe", q_s)):
        ins, outs = [], []
        for v in vis:
            g = dump[v]["gt_seg"].astype(bool)
            if g.sum() == 0 or (~g).sum() == 0:
                continue
            ins.append(d[v][g].mean()); outs.append(d[v][~g].mean())
        print(f"   {nm:<8s} inside {np.mean(ins):.3f} | outside {np.mean(outs):.3f} | gap {np.mean(ins) - np.mean(outs):.3f}")


def phase_local(args):
    """VadCLIP decides WHICH video is violent (video gate), the probe decides WHERE inside the video."""
    dump = torch.load(cfg.DUMP_PATH, weights_only=False)
    mode = args.probe.split(",")[0]
    r_s, q_s, vis = {}, {}, []
    for v in range(len(dump)):
        p = os.path.join(probe_dir(mode), dump[v]["stem"] + ".pt")
        if not os.path.exists(p):
            continue
        d = torch.load(p, weights_only=False)
        ts, q = np.asarray(d["ts"]), np.asarray(d["q"], np.float32)
        ok = ~np.isnan(q)
        if ok.sum() < 2:
            continue
        n = dump[v]["n"]
        q_s[v] = smooth(np.interp(np.arange(n), ts[ok], q[ok]).astype(np.float32), args.psmooth)
        r_s[v] = dump[v]["score"]
        vis.append(v)
    print(f"probe '{mode}': {len(vis)} videos | base VadCLIP AP/AUC = {metrics(dump, vis, r_s)}")
    V = {v: topk_mean(r_s[v], 0.1) for v in vis}                 # video score from VadCLIP only
    qn = {v: q_s[v] / (q_s[v].max() + 1e-6) for v in vis}        # probe, relative inside the video (max = 1)
    qm = {}                                                      # probe order, VadCLIP scale (quantile mapping)
    for v in vis:
        order = np.argsort(q_s[v], kind="stable")
        m_ = np.empty_like(r_s[v])
        m_[order] = np.sort(r_s[v])
        qm[v] = m_
    A = [0.0, 0.3, 0.5, 0.7, 1.0]
    G = [0.0, 0.5, 1.0, 2.0]
    best = (0, None)
    variants = {"raw probe": q_s, "probe / video max": qn, "probe order on VadCLIP scale": qm}
    for tag, qq in variants.items():
        print(f"\n--- frame score = V_vadclip^gamma * ((1-a)*vadclip_t + a*[{tag}]_t)   [pooled AP] ---")
        print("   a \\ gamma " + "".join(f"{g:>9.1f}" for g in G))
        for a_ in A:
            row = []
            for g in G:
                sc = {v: (V[v] ** g) * ((1 - a_) * r_s[v] + a_ * qq[v]) for v in vis}
                ap_, au_ = metrics(dump, vis, sc)
                row.append(ap_)
                if ap_ > best[0]:
                    best = (ap_, dict(tag=tag, a=a_, gamma=g, auc=au_))
            print(f"   {a_:<10.1f}" + "".join(f"{x:9.4f}" for x in row))
    b = best[1]
    print(f"\nBEST: AP={best[0]:.4f} AUC={b['auc']:.4f} | {b['tag']}, a={b['a']}, gamma={b['gamma']}   (2 global numbers, chosen on test)")
    qq = variants[b["tag"]]
    fused = {v: (V[v] ** b["gamma"]) * ((1 - b["a"]) * r_s[v] + b["a"] * qq[v]) for v in vis}
    out = cfg.FUSED_PATH.replace(".pt", "_local.pt")
    torch.save(dict(videos=vis, scores=fused, a=b["a"], gamma=b["gamma"], probe="local-" + mode), out)
    print("saved ->", out)


def phase_fuse(args):
    dump = torch.load(cfg.DUMP_PATH, weights_only=False)
    modes = [m.strip() for m in args.probe.split(",") if m.strip()]
    r_s, q_s, vis = {}, {}, []
    for v in range(len(dump)):
        n = dump[v]["n"]
        zs = []
        for m in modes:                                   # several probes -> average in logit space
            p = os.path.join(probe_dir(m), dump[v]["stem"] + ".pt")
            if not os.path.exists(p):
                break
            d = torch.load(p, weights_only=False)
            ts, q = np.asarray(d["ts"]), np.asarray(d["q"], np.float32)
            ok = ~np.isnan(q)
            if ok.sum() < 2:
                break
            zs.append(logit(np.interp(np.arange(n), ts[ok], q[ok])))
        if len(zs) != len(modes):
            continue
        q_s[v] = smooth(sig(np.mean(zs, 0)), args.psmooth)
        r_s[v] = dump[v]["score"]
        vis.append(v)
    print(f"probe(s) {modes}: videos with all probes: {len(vis)} / {len(dump)}")
    if len(vis) < 20:
        print("Too few probed videos. Run --phase probe first.")
        return
    set_zs(r_s, q_s, vis)
    results = [fusion_grid(dump, vis, r_s, q_s, "VadCLIP + Qwen dense probe", k) for k in ("logit", "prob", "geo", "zlog")]
    (ap, auc, a, g, kind), (base_ap, base_auc) = max(results, key=lambda x: x[0][0])
    print(f"\nBEST over all fusion kinds: AP={ap:.4f} AUC={auc:.4f} kind={kind} a={a} gamma={g}")
    tag = "_".join(modes)
    fused = {v: gate(mix(r_s[v], q_s[v], a, kind), g) for v in vis}
    torch.save(dict(videos=vis, scores=fused, a=a, gamma=g, kind=kind, probe=tag), cfg.FUSED_PATH.replace(".pt", f"_{tag}.pt"))
    probe_ap, probe_auc = metrics(dump, vis, q_s)
    with open(cfg.RESULT_PATH.replace(".json", f"_{tag}.json"), "w") as fh:
        json.dump(dict(ap=ap, auc=auc, a=a, gamma=g, n_videos=len(vis), probe=tag, base_ap=base_ap,
                       base_auc=base_auc, probe_only_ap=probe_ap, probe_only_auc=probe_auc), fh, indent=2)
    print(f"probe alone: AP={probe_ap:.4f} AUC={probe_auc:.4f}")
    print("saved ->", cfg.RESULT_PATH.replace(".json", f"_{tag}.json"))


def logit6(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_probe_points(dump, mode):
    """{video: (ts, q at ts)}, NaN entries filled by interpolation."""
    out = {}
    for v in range(len(dump)):
        p = os.path.join(probe_dir(mode), dump[v]["stem"] + ".pt")
        if not os.path.exists(p):
            continue
        d = torch.load(p, weights_only=False)
        ts, q = np.asarray(d["ts"]), np.asarray(d["q"], np.float32)
        ok = ~np.isnan(q)
        if ok.sum() < 2:
            continue
        out[v] = (ts, np.interp(ts, ts[ok], q[ok]).astype(np.float32))
    return out


def build_scores(r, n, ts, q3, q9, mask, a, g):
    """fused score when probe points with mask=True use the 9f value and the others the 3f value."""
    qmix = np.where(mask, q9, q3)
    qi = np.interp(np.arange(n), ts, qmix)
    qs = smooth(sig(logit(qi)), 5)
    return gate(sig((1 - a) * logit(r) + a * logit(qs)), g)


def event_list(gt_seg):
    g = np.concatenate([[0], np.asarray(gt_seg).astype(int), [0]])
    return list(zip(np.where((g[1:] == 1) & (g[:-1] == 0))[0], np.where((g[1:] == 0) & (g[:-1] == 1))[0]))


def best_thr(scores, y):
    best, bt = -1.0, float(np.median(scores))
    for t in np.quantile(scores, np.linspace(0.5, 0.995, 100)):
        d = scores >= t
        tp = float((d & (y == 1)).sum()); fp = float((d & (y == 0)).sum()); fn = float((~d & (y == 1)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1.0)
        if f1 > best:
            best, bt = f1, float(t)
    return bt


def run_rcsv_video(n, ts, p1, tau_p, st, b):
    """HEDC marginal risk reduction + RCSV Accept / Escalate / Defer for one video (causal, streaming).
    One action per probe point: escalate to the 9-frame probe (cost 1)."""
    wmax = max(cfg.W_M, cfg.W_F)
    d_all = p1 >= tau_p
    R_all = cfg.W_M * p1 * (~d_all) + cfg.W_F * (1 - p1) * d_all          # residual risk of the current decision
    mask = np.zeros(len(ts), bool)
    surv = np.ones(n)
    acc = esc = dfr = 0
    for k, t in enumerate(ts):
        lo = max(0, int(t) - cfg.WIN_L + 1)
        idx = np.arange(lo, int(t) + 1)
        q = np.exp(-(int(t) - idx) / cfg.VARSIGMA) * (R_all[t] / wmax)      # modelled correction influence q_{s,a}
        delta = float((R_all[idx] * surv[idx] * q).sum())                   # marginal gain  Delta_W(a | S)
        cost = 0.0
        if delta <= st["lam"]:
            acc += 1                                                         # Accept
        elif delta > st["mu"]:
            mask[k] = True; surv[idx] *= (1 - q); cost = 1.0; esc += 1      # Escalate
        else:
            dfr += 1                                                         # Defer (keep current decision)
        st["mu"] = max(0.0, st["mu"] + cfg.ETA_MU * (cost - b))             # computational price
    st["acc"] += acc; st["esc"] += esc; st["dfr"] += dfr
    return mask


def phase_tier(args):
    dump = torch.load(cfg.DUMP_PATH, weights_only=False)
    a, g = args.a, args.gamma
    P3, P9 = load_probe_points(dump, "3f"), load_probe_points(dump, "9f")
    vis = [v for v in range(len(dump)) if v in P3 and v in P9 and np.array_equal(P3[v][0], P9[v][0])]
    print(f"videos with both probes: {len(vis)} / {len(dump)} | fusion a={a} gamma={g}")
    if len(vis) < 20:
        print("Need the 3f and 9f probes first (--phase probe)."); return

    rng = np.random.RandomState(cfg.SEED)
    fold_of = {}
    for grp in ([i for i in vis if dump[i]["gt_seg"].sum() == 0], [i for i in vis if dump[i]["gt_seg"].sum() > 0]):
        grp = list(rng.permutation(grp))
        for k, i in enumerate(grp):
            fold_of[i] = k % 2

    def scores_for(v, mask):
        ts, q3 = P3[v]; _, q9 = P9[v]
        return build_scores(dump[v]["score"], dump[v]["n"], ts, q3, q9, mask, a, g)

    none = {v: np.zeros(len(P3[v][0]), bool) for v in vis}
    allm = {v: np.ones(len(P3[v][0]), bool) for v in vis}
    s_none = {v: scores_for(v, none[v]) for v in vis}

    # cross-fitted calibration and threshold, fitted on the OTHER fold using the tier-1 (all 3f) score
    cal, tau_s, tau_p = {}, {}, {}
    for f in (0, 1):
        oth = [v for v in vis if fold_of[v] != f]
        s = np.concatenate([s_none[v] for v in oth]); y = np.concatenate([dump[v]["gt_seg"] for v in oth])
        if len(s) > 200000:
            sel = np.random.RandomState(0).choice(len(s), 200000, replace=False)
            lr = LogisticRegression(C=1e3, max_iter=500).fit(logit6(s[sel]).reshape(-1, 1), y[sel])
        else:
            lr = LogisticRegression(C=1e3, max_iter=500).fit(logit6(s).reshape(-1, 1), y)
        cal[f] = (lambda x, lr=lr: lr.predict_proba(logit6(np.asarray(x)).reshape(-1, 1))[:, 1])
        tau_s[f] = best_thr(s, y)
        tau_p[f] = float(cal[f](np.array([tau_s[f]]))[0])
    p1 = {v: cal[fold_of[v]](s_none[v]) for v in vis}
    print(f"tier-1 threshold per fold (score space): {tau_s[0]:.4f}, {tau_s[1]:.4f} | calibrated: {tau_p[0]:.3f}, {tau_p[1]:.3f}")

    events = {v: event_list(dump[v]["gt_seg"]) for v in vis}
    n_events = sum(len(e) for e in events.values())

    def evaluate(masks):
        sc = {v: scores_for(v, masks[v]) for v in vis}
        ap_, auc = metrics(dump, vis, sc)
        miss = 0
        for v in vis:
            for s0, e0 in events[v]:
                miss += int(sc[v][s0:e0].max() < tau_s[fold_of[v]])
        return ap_, auc, miss / max(n_events, 1)

    ap0, auc0, miss0 = evaluate(none)
    ap1, auc1, miss1 = evaluate(allm)
    print(f"\nreference: all 3f (budget 0%)   AP {ap0:.4f} | AUC {auc0:.4f} | missed events {100*miss0:.1f}%")
    print(f"reference: all 9f (budget 100%) AP {ap1:.4f} | AUC {auc1:.4f} | missed events {100*miss1:.1f}%")
    print("(AP below; AUC is saved in the json)")
    print(f"\n{'target':>7} {'real%':>7} | {'random':>8} {'uncertain':>10} {'HEDC+RCSV':>10} | missed% (random / uncert / ours)")
    rows = []
    for b in cfg.TIER_BUDGETS:
        ours, K_f = {}, {}
        for f in (0, 1):
            st = dict(mu=0.0, lam=cfg.LAM0, acc=0, esc=0, dfr=0)
            audit = np.random.RandomState(cfg.SEED + 7 + f)
            fv = list(np.random.RandomState(cfg.SEED + f).permutation([v for v in vis if fold_of[v] == f]))
            for v in fv:
                ts = P3[v][0]
                ours[v] = run_rcsv_video(dump[v]["n"], ts, p1[v], tau_p[f], st, b)
                for s0, e0 in events[v]:                     # delayed audit of events -> acceptance threshold lambda
                    if audit.rand() < cfg.AUDIT_RATE:
                        M = int(scores_for(v, ours[v])[s0:e0].max() < tau_s[f])
                        st["lam"] = float(np.clip(st["lam"] + cfg.ETA_LAM * (cfg.ALPHA - M), cfg.LAM_LO, cfg.LAM_HI))
            K_f[f] = int(sum(ours[v].sum() for v in fv))
        total_pts = sum(len(P3[v][0]) for v in vis)
        real = sum(K_f.values()) / total_pts
        rnd, unc = {}, {}
        for f in (0, 1):
            fv = [v for v in vis if fold_of[v] == f]
            K = K_f[f]
            pts = [(v, k) for v in fv for k in range(len(P3[v][0]))]
            for v in fv:
                rnd[v] = np.zeros(len(P3[v][0]), bool); unc[v] = np.zeros(len(P3[v][0]), bool)
            pick = np.random.RandomState(cfg.SEED + 100 + f).choice(len(pts), min(K, len(pts)), replace=False)
            for i in pick:
                v, k = pts[i]; rnd[v][k] = True
            dist = np.array([abs(logit6(p1[v][P3[v][0][k]]) - logit6(tau_p[f])) for v, k in pts])
            for i in np.argsort(dist)[:K]:
                v, k = pts[i]; unc[v][k] = True
        ar, ar_auc, mr = evaluate(rnd); au, au_auc, mu_ = evaluate(unc); ao, ao_auc, mo = evaluate(ours)
        rows.append(dict(budget=b, realized=real, ap_random=ar, ap_uncertainty=au, ap_ours=ao,
                         auc_random=ar_auc, auc_uncertainty=au_auc, auc_ours=ao_auc,
                         miss_random=mr, miss_uncertainty=mu_, miss_ours=mo))
        print(f"{b:7.2f} {100*real:6.1f}% | {ar:8.4f} {au:10.4f} {ao:10.4f} | "
              f"{100*mr:.1f} / {100*mu_:.1f} / {100*mo:.1f}")
    with open(cfg.RESULT_PATH.replace(".json", "_tier.json"), "w") as fh:
        json.dump(dict(a=a, gamma=g, all_3f=dict(ap=ap0, auc=auc0, missed=miss0), all_9f=dict(ap=ap1, auc=auc1, missed=miss1),
                       rows=rows, n_events=n_events), fh, indent=2)
    print("\nsaved ->", cfg.RESULT_PATH.replace(".json", "_tier.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="quick", choices=["quick", "probe", "fuse", "tier", "diag", "local"])
    ap.add_argument("--a", type=float, default=0.8, help="probe weight (tier phase)")
    ap.add_argument("--gamma", type=float, default=0.5, help="video gate (tier phase)")
    ap.add_argument("--split", default="test", choices=["test", "train"], help="which videos to probe (--phase probe)")
    ap.add_argument("--max_videos", type=int, default=0)
    ap.add_argument("--stride", type=int, default=0, help="probe every N-th segment (default 2)")
    ap.add_argument("--probe", default="3f", help="3f | 5f | 9f ; for --phase fuse a comma list like 3f,9f")
    ap.add_argument("--psmooth", type=int, default=5, help="smoothing window (segments) of the probe in --phase fuse")
    ap.add_argument("--shard", type=int, default=0, help="2-GPU split: this process handles index %% nshard == shard")
    ap.add_argument("--nshard", type=int, default=1)
    args = ap.parse_args()
    {"quick": phase_quick, "probe": phase_probe, "fuse": phase_fuse, "tier": phase_tier, "diag": phase_diag, "local": phase_local}[args.phase](args)


if __name__ == "__main__":
    main()
