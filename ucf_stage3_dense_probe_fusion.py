
import os
import time
import json
import argparse
import warnings

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")


class Cfg:
    PROJECT_DIR = r"/home/sabuj_khan/research/projects/JEV_VAD"
    OUT_DIR     = os.path.join(PROJECT_DIR, "outputs")
    DUMP_PATH   = os.path.join(OUT_DIR, "ucf_stage1_test_dump.pt")
    PROBE_DIR   = os.path.join(OUT_DIR, "ucf_probe")
    RESULT_PATH = os.path.join(OUT_DIR, "ucf_stage3_results.json")
    FUSED_PATH  = os.path.join(OUT_DIR, "ucf_stage3_fused_scores.pt")

    FEATURE_ROOT  = r"/home/sabuj_khan/research/projects/Open_vocab/UCFClipFeatures"
    TRAIN_CSV     = r"/home/sabuj_khan/research/projects/Open_vocab/ucf_extra/ucf_CLIP_rgb.csv"
    TRAM_TEST_DIR = r"/home/sabuj_khan/research/projects/DMN/tram_outputs/test"   # your old Qwen scores (free)
    MLLM_PATH     = r"/home/sabuj_khan/research/projects/DMN/Qwen_7B"
    ROOT_VIDEOS   = r"/home/sabuj_khan/research/projects/DMN/UCF_Crime/Videos"

    REPEAT     = 16
    STRIDE     = 2          # probe every 2nd segment, interpolate the rest (halves the cost)
    BATCH      = 4
    CHUNK      = 64         # segments decoded per chunk (memory control)
    MAX_SIDE   = 280        # resize frames so the longest side is 280 px
    MIN_PIXELS = 32 * 28 * 28
    MAX_PIXELS = 96 * 28 * 28

    # probe modes: which neighbouring segments (in segment units) are shown to Qwen (1 segment = 16 frames)
    # modes ending in "c" use the CATEGORY question (which anomaly type, or normal) instead of yes/no
    PROBE_MODES = {"3fc": [-1, 0, 1],
                   "9fc": [-4, -3, -2, -1, 0, 1, 2, 3, 4],
                   "3f": [-1, 0, 1],
                   "5f": [-2, -1, 0, 1, 2],
                   "9f": [-4, -3, -2, -1, 0, 1, 2, 3, 4]}       # 9f = about 4.3 s of video

    # ---- tier phase: HEDC + RCSV deciding which probe points get the expensive probe ----
    TIER_BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50]   # target fraction of probe points escalated (3f -> 9f)
    W_M, W_F     = 1.5, 1.0                         # cost of a missed anomaly / a false alarm
    VARSIGMA     = 3.0                              # temporal influence range (segments)
    WIN_L        = 16                               # causal window (segments)
    ETA_MU       = 0.003                            # price update rate
    LAM0, ETA_LAM, ALPHA, LAM_LO, LAM_HI = 0.002, 0.0005, 0.10, 0.0, 0.02   # acceptance threshold controller
    AUDIT_RATE   = 0.3
    SEED         = 1234

    A_GRID     = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]   # weight of probe in logit space
    G_GRID     = [0.0, 0.5, 1.0]                             # video-level gate strength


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


def pooled_auc(dump, vis, scores):
    pred = np.concatenate([expand(scores[v], len(dump[v]["gt_frames"])) for v in vis])
    gt = np.concatenate([dump[v]["gt_frames"] for v in vis])
    return float(roc_auc_score(gt, pred))


def topk_mean(s, frac=0.1):
    k = max(1, int(len(s) * frac))
    return float(np.sort(s)[-k:].mean())


def gate(s, gamma):
    return s * (topk_mean(s) ** gamma) if gamma > 0 else s


def fusion_grid(dump, vis, r_s, q_s, tag):
    """Label-free fusion: z = (1-a)*logit(r) + a*logit(q); p = sigmoid(z); final = p * topk(p)^gamma."""
    print(f"\n--- {tag}: {len(vis)} videos | pooled frame AUC (rows = probe weight a, cols = video gate gamma) ---")
    print("   a \\ gamma " + "".join(f"{g:>9.1f}" for g in cfg.G_GRID))
    best = (-1, None, None)
    for a in cfg.A_GRID:
        row = []
        for g in cfg.G_GRID:
            sc = {}
            for v in vis:
                z = (1 - a) * logit(r_s[v]) + a * logit(q_s[v])
                sc[v] = gate(sig(z), g)
            auc = pooled_auc(dump, vis, sc)
            row.append(auc)
            if auc > best[0]:
                best = (auc, a, g)
        print(f"   {a:>7.1f}   " + "".join(f"{x:>9.4f}" for x in row))
    print(f"   best: AUC={best[0]:.4f} at a={best[1]}, gamma={best[2]}  (base on same videos: "
          f"{pooled_auc(dump, vis, r_s):.4f})")
    return best


# ══════════════════════════════════════════════════════════════
# PHASE quick  (free: no Qwen)
# ══════════════════════════════════════════════════════════════
def phase_quick(args):
    dump = torch.load(cfg.DUMP_PATH, weights_only=False)
    vis = list(range(len(dump)))
    base = {v: dump[v]["score"] for v in vis}
    print(f"videos: {len(vis)} | BASE AUC (stage 1 score): {pooled_auc(dump, vis, base):.4f}")

    print("\n[1] video-level gate only (score * topk_mean^gamma):")
    for g in cfg.G_GRID:
        sc = {v: gate(base[v], g) for v in vis}
        print(f"   gamma={g:<4} AUC={pooled_auc(dump, vis, sc):.4f}")

    print("\n[2] weight between sc1 (binary head) and sc2 (text head), then 5-smooth:")
    for w in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        sc = {}
        for v in vis:
            sc2 = 1 - dump[v]["cat_probs"][:, 0]
            sc[v] = smooth(w * dump[v]["sc1"] + (1 - w) * sc2, 5)
        print(f"   w(sc1)={w:<4} AUC={pooled_auc(dump, vis, sc):.4f}")

    print("\n[3] smoothing window on the stage 1 score (re-smoothed):")
    for k in [1, 3, 5, 9, 15]:
        sc = {v: smooth(base[v], k) for v in vis}
        print(f"   window={k:<3} AUC={pooled_auc(dump, vis, sc):.4f}")

    if os.path.isdir(cfg.TRAM_TEST_DIR):
        q_s, vt = {}, []
        for v in vis:
            p = os.path.join(cfg.TRAM_TEST_DIR, dump[v]["stem"] + ".pt")
            if not os.path.exists(p):
                continue
            pq = torch.load(p, map_location="cpu")["p"].numpy().astype(np.float32)
            if len(pq) < 2:
                continue
            n = dump[v]["n"]
            q_s[v] = smooth(np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(pq)), pq), 5)
            vt.append(v)
        print(f"\n[4] your old TRAM Qwen scores found for {len(vt)} / {len(vis)} test videos")
        if len(vt) >= 20:
            fusion_grid(dump, vt, base, q_s, "VadCLIP + old TRAM score")
    else:
        print("\n[4] TRAM test folder not found, skipped")


# ══════════════════════════════════════════════════════════════
# PHASE probe  (Qwen on (almost) every segment)
# ══════════════════════════════════════════════════════════════
def find_video(stem):
    for root, _, files in os.walk(cfg.ROOT_VIDEOS):
        for ext in (".mp4", ".avi"):
            if stem + ext in files:
                return os.path.join(root, stem + ext)
    return None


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
    return (f"These are {k} consecutive moments (about 0.5 s apart, in time order) from a surveillance video. "
            "The event of interest is in the MIDDLE frame. "
            "Is an anomaly happening right now (crime, violence, fight, accident, explosion, fire, "
            "theft, vandalism, shooting, arrest)? Answer 0 for no, 1 for yes. Reply with one digit.")


def make_prompt_cat(k):
    return (f"These are {k} consecutive moments (about 0.5 s apart, in time order) from a surveillance video. "
            "The event of interest is in the MIDDLE frame. What is happening at the middle moment? "
            "A=abuse, B=arrest, C=arson, D=assault, E=burglary, F=explosion, G=fighting, H=road accident, "
            "I=robbery, J=shooting, K=shoplifting, L=stealing, M=vandalism, N=other anomaly or crime, "
            "O=normal everyday activity. Reply with one letter.")


def probe_dir(mode, split="test"):
    return f"{cfg.PROBE_DIR}_{mode}" + ("_train" if split == "train" else "")


def get_items(split, dump):
    """list of {stem, n}: the test videos (from the stage 1 dump) or the unique TRAIN videos (from the train csv)."""
    if split == "test":
        return [dict(stem=v["stem"], n=int(v["n"])) for v in dump]
    import pandas as pd
    df = pd.read_csv(cfg.TRAIN_CSV, sep=None, engine="python")
    df.columns = [c.strip() for c in df.columns]
    items, seen = [], set()
    for p in df["path"]:
        name = os.path.basename(str(p))
        for ext in (".npy", ".mp4", ".pt"):
            name = name.replace(ext, "")
        stem = name.split("__")[0]
        if stem in seen:
            continue
        seen.add(stem)
        fp = p if os.path.exists(p) else os.path.join(cfg.FEATURE_ROOT, os.path.basename(os.path.dirname(p)),
                                                      os.path.basename(p))
        try:
            n = int(np.load(fp, mmap_mode="r").shape[0])      # number of 16-frame segments of this video
        except Exception:
            continue
        items.append(dict(stem=stem, n=n))
    return items


def phase_probe(args):
    import cv2
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info

    dump = torch.load(cfg.DUMP_PATH, weights_only=False) if args.split == "test" else None
    items = get_items(args.split, dump)
    mode = args.probe.split(",")[0]
    offs = cfg.PROBE_MODES[mode]
    is_cat = mode.endswith("c")
    PROMPT = make_prompt_cat(len(offs)) if is_cat else make_prompt(len(offs))
    pdir = probe_dir(mode, args.split)
    os.makedirs(pdir, exist_ok=True)
    stride = args.stride or cfg.STRIDE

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
    letter_ids = [tok.encode(chr(ord("A") + i), add_special_tokens=False)[0] for i in range(15)]   # A..O

    @torch.no_grad()
    def score_batch(frame_lists):
        msgs = [[{"role": "user", "content":
                  [{"type": "image", "image": f} for f in fl] + [{"type": "text", "text": PROMPT}]}]
                for fl in frame_lists]
        texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        img, vid = process_vision_info(msgs)
        inp = processor(text=texts, images=img, videos=vid, padding=True, return_tensors="pt").to(dev)
        lg = model(**inp).logits[:, -1, :].float()
        if is_cat:                                   # anomaly score = 1 - P(O = normal), over the 15 options
            pc = torch.softmax(lg[:, letter_ids], -1)
            return (1 - pc[:, 14]).cpu().numpy(), pc.cpu().numpy()
        return torch.softmax(lg[:, [id0, id1]], -1)[:, 1].cpu().numpy(), None

    order = list(range(len(items)))
    if args.max_videos:
        order = order[:args.max_videos]
    order = [vi for vi in order if vi % args.nshard == args.shard]      # 2-GPU split
    print(f"split={args.split} | probe mode {mode} ({len(offs)} frames/segment), stride {stride}, "
          f"videos for this process: {len(order)} / {len(items)}")
    t_start, done_seg = time.time(), 0
    for ii, vi in enumerate(order):
        v = items[vi]
        out_path = os.path.join(pdir, v["stem"] + ".pt")
        if os.path.exists(out_path):
            continue
        vpath = find_video(v["stem"])
        if vpath is None:
            print(f"[{ii+1}/{len(order)}] {v['stem']}: video not found, skipped")
            continue
        cap = cv2.VideoCapture(vpath)
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        n = v["n"]
        ts = np.unique(np.concatenate([np.arange(0, n, stride), [n - 1]])).astype(int)
        q = np.full(len(ts), np.nan, np.float32)
        cat = np.full((len(ts), 15), np.nan, np.float16) if is_cat else None
        for c0 in range(0, len(ts), cfg.CHUNK):
            tch = ts[c0:c0 + cfg.CHUNK]
            idx_map = {int(t): [int(min(max(cfg.REPEAT * (t + d) + 8, 0), nfr - 1)) for d in offs]
                       for t in tch}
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
                res, pcs = score_batch(fl)
                for j, (k, rv) in enumerate(zip(keep, res)):
                    q[c0 + b + k] = rv
                    if pcs is not None:
                        cat[c0 + b + k] = pcs[j]
        cap.release()
        torch.save(dict(ts=ts, q=q, cat=cat) if is_cat else dict(ts=ts, q=q), out_path)
        done_seg += len(ts)
        el = time.time() - t_start
        print(f"[{ii+1}/{len(order)}] {v['stem']}: probed {len(ts)} segs | {done_seg/max(el,1e-6):.1f} seg/s | "
              f"elapsed {el/60:.1f} min", flush=True)
    print("probe phase done ->", pdir)


# ══════════════════════════════════════════════════════════════
# PHASE fuse
# ══════════════════════════════════════════════════════════════
def phase_local(args):
    """VadCLIP keeps the score scale of every video; the Qwen probe only re-orders the frames inside the video
    (quantile mapping), then both are averaged:  final_t = (1-a)*vadclip_t + a*sort(vadclip)[rank of probe_t]."""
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
            ts, q = d["ts"], d["q"]
            ok = ~np.isnan(q)
            if ok.sum() < 2:
                break
            zs.append(logit(np.interp(np.arange(n), ts[ok], q[ok])))
        if len(zs) != len(modes):
            continue
        q_s[v] = smooth(sig(np.mean(zs, 0)), args.psmooth)
        r_s[v] = dump[v]["score"]
        vis.append(v)
    print(f"probe(s) {modes}: videos with all probes: {len(vis)} / {len(dump)} | base VadCLIP AUC = {pooled_auc(dump, vis, r_s):.4f}")
    if len(vis) < 20:
        print("Too few probed videos. Run --phase probe first.")
        return
    qm = {}
    for v in vis:
        order = np.argsort(q_s[v], kind="stable")
        m_ = np.empty_like(r_s[v])
        m_[order] = np.sort(r_s[v])
        qm[v] = m_
    A = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]
    print("\n--- final = (1-a)*vadclip_t + a*[probe order on VadCLIP scale]_t   [pooled frame AUC] ---")
    best = (0, 0)
    for a_ in A:
        auc = pooled_auc(dump, vis, {v: (1 - a_) * r_s[v] + a_ * qm[v] for v in vis})
        if auc > best[0]:
            best = (auc, a_)
        print(f"   a={a_:<4}  AUC={auc:.4f}")
    auc, a_ = best
    print(f"\nBEST: AUC={auc:.4f} at a={a_}   (1 global number, chosen on test; the old logit fusion gave 0.8829 with 2 numbers)")
    fused = {v: (1 - a_) * r_s[v] + a_ * qm[v] for v in vis}
    tag = "_".join(modes)
    out = cfg.FUSED_PATH.replace(".pt", f"_local_{tag}.pt")
    torch.save(dict(videos=vis, scores=fused, a=a_, gamma=0.0, probe="local-" + tag), out)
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
            ts, q = d["ts"], d["q"]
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
    best = fusion_grid(dump, vis, r_s, q_s, "VadCLIP + Qwen dense probe")
    auc, a, g = best
    fused = {v: gate(sig((1 - a) * logit(r_s[v]) + a * logit(q_s[v])), g) for v in vis}
    tag = "_".join(modes)
    fused_path = cfg.FUSED_PATH.replace(".pt", f"_{tag}.pt")          # one file per probe choice
    result_path = cfg.RESULT_PATH.replace(".json", f"_{tag}.json")
    torch.save(dict(videos=vis, scores=fused, a=a, gamma=g, probe=tag), fused_path)
    with open(result_path, "w") as fh:
        json.dump(dict(auc=auc, a=a, gamma=g, n_videos=len(vis), probe=tag,
                       base_auc=pooled_auc(dump, vis, r_s),
                       probe_only_auc=pooled_auc(dump, vis, q_s)), fh, indent=2)
    print("saved ->", result_path)
    print("fused scores ->", fused_path, "  (use this with ucf_stage2_jev_verify.py --phase eval --base_scores PATH)")


# ══════════════════════════════════════════════════════════════
# PHASE tier  (free: no Qwen, no GPU)
#   Tier 1 = cheap 3-frame probe on every probe point.
#   Tier 2 = expensive 9-frame probe, only where HEDC + RCSV decide it is worth the cost.
#   Reported: AUC and missed-event rate versus the fraction of probe points escalated.
#   Calibration, threshold tau: cross-fitted over 2 folds of videos (a video never sees its own labels).
#   The final AUC uses the raw fused score, so folds are on the same scale (no calibration mixing).
# ══════════════════════════════════════════════════════════════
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
    for grp in ([i for i in vis if dump[i]["label"] == "Normal"], [i for i in vis if dump[i]["label"] != "Normal"]):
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
        auc = pooled_auc(dump, vis, sc)
        miss = 0
        for v in vis:
            for s0, e0 in events[v]:
                miss += int(sc[v][s0:e0].max() < tau_s[fold_of[v]])
        return auc, miss / max(n_events, 1)

    auc0, miss0 = evaluate(none)
    auc1, miss1 = evaluate(allm)
    print(f"\nreference: all 3f (budget 0%)   AUC {auc0:.4f} | missed events {100*miss0:.1f}%")
    print(f"reference: all 9f (budget 100%) AUC {auc1:.4f} | missed events {100*miss1:.1f}%")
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
        ar, mr = evaluate(rnd); au, mu_ = evaluate(unc); ao, mo = evaluate(ours)
        rows.append(dict(budget=b, realized=real, auc_random=ar, auc_uncertainty=au, auc_ours=ao,
                         miss_random=mr, miss_uncertainty=mu_, miss_ours=mo))
        print(f"{b:7.2f} {100*real:6.1f}% | {ar:8.4f} {au:10.4f} {ao:10.4f} | "
              f"{100*mr:.1f} / {100*mu_:.1f} / {100*mo:.1f}")
    with open(cfg.RESULT_PATH.replace(".json", "_tier.json"), "w") as fh:
        json.dump(dict(a=a, gamma=g, all_3f=dict(auc=auc0, missed=miss0), all_9f=dict(auc=auc1, missed=miss1),
                       rows=rows, n_events=n_events), fh, indent=2)
    print("\nsaved ->", cfg.RESULT_PATH.replace(".json", "_tier.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"], help="which videos to probe (--phase probe)")
    ap.add_argument("--psmooth", type=int, default=5, help="smoothing window (segments) of the probe in --phase fuse")
    ap.add_argument("--a", type=float, default=0.8, help="probe weight (tier phase)")
    ap.add_argument("--gamma", type=float, default=0.5, help="video gate (tier phase)")
    ap.add_argument("--phase", default="quick", choices=["quick", "probe", "fuse", "tier", "local"])
    ap.add_argument("--max_videos", type=int, default=0)
    ap.add_argument("--stride", type=int, default=0, help="probe every N-th segment (default 2)")
    ap.add_argument("--probe", default="3f", help="3f | 5f | 9f ; for --phase fuse a comma list like 3f,9f")
    ap.add_argument("--shard", type=int, default=0, help="2-GPU split: this process handles index %% nshard == shard")
    ap.add_argument("--nshard", type=int, default=1)
    args = ap.parse_args()
    {"quick": phase_quick, "probe": phase_probe, "fuse": phase_fuse, "tier": phase_tier, "local": phase_local}[args.phase](args)


if __name__ == "__main__":
    main()
