
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import random
import shutil
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import pdist, squareform

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
class Cfg:
    FEATURE_ROOT = r"/home/sabuj_khan/research/projects/Open_vocab/UCFClipFeatures"
    EXTRA_DIR    = r"/home/sabuj_khan/research/projects/Open_vocab/ucf_extra"
    TRAIN_CSV    = os.path.join(EXTRA_DIR, "ucf_CLIP_rgb.csv")
    TEST_CSV     = os.path.join(EXTRA_DIR, "ucf_CLIP_rgbtest.csv")
    GT_NPY       = os.path.join(EXTRA_DIR, "gt_ucf.npy")

    PROJECT_DIR  = r"/home/sabuj_khan/research/projects/JEV_VAD"
    OUT_DIR      = os.path.join(PROJECT_DIR, "outputs")
    DUMP_PATH    = os.path.join(OUT_DIR, "ucf_stage1_test_dump.pt")      # canonical (read by file 2 and 3)
    TAG          = "run"
    USE_PROBE     = False      # feed the Qwen probe (file 3) to the model as an extra input channel
    PROBE_MODE    = "3f"
    PROBE_LR_MULT = 50.0       # probe layers start from zero, so they need a larger learning rate

    FEAT_DIM      = 512
    T             = 256
    REPEAT        = 16
    EMBED_DIM     = 512
    VISUAL_WIDTH  = 512
    VISUAL_HEAD   = 1
    VISUAL_LAYERS = 2
    ATTN_WINDOW   = 8

    # recipe values (overwritten by apply_recipe)
    RECIPE        = "vadclip"
    EPOCHS        = 10
    BATCH_SIZE    = 64
    LR            = 2e-5
    WEIGHT_DECAY  = 5e-4
    MILESTONES    = [4, 8]
    PATIENCE      = 99
    LEARN_PROMPT  = True
    PROMPT_PREFIX = 10
    PROMPT_POSTFIX = 10
    LAMBDA_SEP    = 0.1
    EMA           = 0.99
    SEED          = 1234
    DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

    CATEGORIES = [
        "Normal", "Abuse", "Arrest", "Arson", "Assault", "Burglary",
        "Explosion", "Fighting", "RoadAccidents", "Robbery",
        "Shooting", "Shoplifting", "Stealing", "Vandalism",
    ]
    LABEL_MAP = {
        'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest',
        'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary',
        'Explosion': 'explosion', 'Fighting': 'fighting',
        'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery',
        'Shooting': 'shooting', 'Shoplifting': 'shoplifting',
        'Stealing': 'stealing', 'Vandalism': 'vandalism',
    }


cfg = Cfg()


def apply_recipe(args):
    cfg.RECIPE = args.recipe
    if args.recipe == "legacy":
        cfg.EPOCHS, cfg.BATCH_SIZE, cfg.LR = 25, 16, 5e-5
        cfg.PATIENCE, cfg.LEARN_PROMPT, cfg.LAMBDA_SEP, cfg.EMA = 8, False, 0.0, 0.0
    if args.no_prompt_learn:
        cfg.LEARN_PROMPT = False
    if args.epochs:
        cfg.EPOCHS = args.epochs
    if args.ema is not None:
        cfg.EMA = args.ema
    cfg.SEED = args.seed
    cfg.USE_PROBE = bool(args.probe)
    if args.probe:
        cfg.PROBE_MODE = args.probe
    ptag = f"_probe{args.probe}" if args.probe else ""
    cfg.TAG = args.tag if args.tag else f"{args.recipe}{ptag}_s{args.seed}"


def ckpt_path(kind):
    return os.path.join(cfg.OUT_DIR, "checkpoint", f"ucf_vadclip_{cfg.TAG}_{kind}.pth")


def dump_path_for(tag):
    return os.path.join(cfg.OUT_DIR, f"ucf_stage1_test_dump_{tag}.pt")


def seed_all(s):
    torch.manual_seed(s)
    np.random.seed(s)
    random.seed(s)


# ══════════════════════════════════════════════════════════════
# UTILS
# ══════════════════════════════════════════════════════════════
def get_stem(path_or_name):
    name = os.path.basename(str(path_or_name))
    for ext in (".npy", ".mp4", ".pt"):
        name = name.replace(ext, "")
    if "__" in name:
        name = name.split("__")[0]
    return name


def fix_path(p):
    if os.path.exists(p):
        return p
    return os.path.join(cfg.FEATURE_ROOT,
                        os.path.basename(os.path.dirname(p)),
                        os.path.basename(p))


def get_prompt_text():
    return list(cfg.LABEL_MAP.values())


def uniform_extract(feat, t_max):
    new_feat = np.zeros((t_max, feat.shape[1]), np.float32)
    r = np.linspace(0, len(feat), t_max + 1, dtype=np.int32)
    for i in range(t_max):
        if r[i] != r[i + 1]:
            new_feat[i] = np.mean(feat[r[i]:r[i + 1]], 0)
        else:
            new_feat[i] = feat[min(r[i], len(feat) - 1)]
    return new_feat


def pad_feat(feat, min_len):
    if feat.shape[0] <= min_len:
        return np.pad(feat, ((0, min_len - feat.shape[0]), (0, 0)), mode='constant')
    return feat


def process_feat(feat, length):
    if feat.shape[0] > length:
        return uniform_extract(feat, length), length
    return pad_feat(feat, length), feat.shape[0]


def process_split(feat, length):
    n = feat.shape[0]
    if n < length:
        return pad_feat(feat, length)[np.newaxis], n
    chunks = []
    for i in range(int(n / length) + 1):
        chunks.append(pad_feat(feat[i * length:(i + 1) * length], length)[np.newaxis])
    return np.concatenate(chunks, 0), n


def smooth5(x):
    if len(x) > 5:
        return np.convolve(x, np.ones(5) / 5.0, mode='same')
    return x


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def probe_path(stem, split):
    d = os.path.join(cfg.OUT_DIR, f"ucf_probe_{cfg.PROBE_MODE}" + ("_train" if split == "train" else ""))
    return os.path.join(d, stem + ".pt")


def probe_logit_seq(stem, L, split):
    """Qwen probe (made by file 3) -> logit sequence of length L, aligned to the VadCLIP segments."""
    d = torch.load(probe_path(stem, split), weights_only=False)
    ts, q = np.asarray(d["ts"], np.float64), np.asarray(d["q"], np.float64)
    ok = ~np.isnan(q)
    if ok.sum() < 2:
        return np.zeros(L, np.float32)
    n_p = int(ts.max()) + 1
    pos = np.arange(L) * ((n_p - 1) / max(L - 1, 1))          # map feature index -> probe index (same video)
    qi = smooth5(np.interp(pos, ts[ok], q[ok]))
    return np.clip(_logit(qi), -6, 6).astype(np.float32)


def add_probe_channel(feat, stem, split):
    try:
        q = probe_logit_seq(stem, len(feat), split)
    except Exception:
        q = np.zeros(len(feat), np.float32)
    return np.concatenate([feat, q[:, None]], 1)


# ══════════════════════════════════════════════════════════════
# LAYERS (unchanged from your VadCLIP code)
# ══════════════════════════════════════════════════════════════
class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        orig = x.dtype
        return super().forward(x.float()).type(orig)


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head, attn_mask=None):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x, padding_mask=None):
        pm = padding_mask.to(dtype=bool, device=x.device) if padding_mask is not None else None
        am = self.attn_mask.to(device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, key_padding_mask=pm, attn_mask=am)[0]

    def forward(self, x):
        x, pm = x
        x = x + self.attention(self.ln_1(x), pm)
        x = x + self.mlp(self.ln_2(x))
        return (x, pm)


class Transformer(nn.Module):
    def __init__(self, width, layers, heads, attn_mask=None):
        super().__init__()
        self.resblocks = nn.Sequential(*[
            ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)
        ])

    def forward(self, x):
        return self.resblocks(x)


class GraphConvolution(Module):
    def __init__(self, in_f, out_f, bias=False, residual=True):
        super().__init__()
        self.in_features = in_f
        self.out_features = out_f
        self.weight = Parameter(torch.FloatTensor(in_f, out_f))
        self.bias = Parameter(torch.FloatTensor(out_f)) if bias else None
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            self.bias.data.fill_(0.1)
        if not residual:
            self.residual = lambda x: 0
        elif in_f == out_f:
            self.residual = lambda x: x
        else:
            self.residual = nn.Conv1d(in_f, out_f, kernel_size=5, padding=2)

    def forward(self, inp, adj):
        out = adj.matmul(inp.matmul(self.weight))
        if self.bias is not None:
            out = out + self.bias
        if self.in_features != self.out_features and callable(self.residual):
            res = self.residual(inp.permute(0, 2, 1)).permute(0, 2, 1)
            out = out + res
        else:
            out = out + self.residual(inp)
        return out


class DistanceAdj(Module):
    def __init__(self):
        super().__init__()
        self.sigma = Parameter(torch.FloatTensor(1))
        self.sigma.data.fill_(0.1)

    def forward(self, batch_size, max_seqlen):
        arith = np.arange(max_seqlen).reshape(-1, 1)
        dist = pdist(arith, metric='cityblock').astype(np.float32)
        dist = torch.from_numpy(squareform(dist)).to(cfg.DEVICE)
        dist = torch.exp(-dist / torch.exp(torch.tensor(1.)))
        return dist.unsqueeze(0).repeat(batch_size, 1, 1)


# ══════════════════════════════════════════════════════════════
# DATASETS
# ══════════════════════════════════════════════════════════════
class UCFTrainDataset(Dataset):
    def __init__(self, csv_path, normal=True):
        df = pd.read_csv(csv_path, sep=None, engine="python")
        df.columns = [c.strip() for c in df.columns]
        df["label"] = df["label"].str.strip()
        df["fpath"] = df["path"].apply(fix_path)
        if normal:
            df = df[df["label"] == "Normal"].reset_index(drop=True)
        else:
            df = df[df["label"] != "Normal"].reset_index(drop=True)
        df["stem"] = df["path"].apply(get_stem)
        if cfg.USE_PROBE:                                     # keep only videos that already have a train probe
            df = df[df["stem"].apply(lambda s: os.path.exists(probe_path(s, "train")))]
        self.df = df.reset_index(drop=True)
        print(f"  {'Normal' if normal else 'Anomaly'} train clips: {len(self.df)}"
              f"{' (with probe)' if cfg.USE_PROBE else ''}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            feat = np.load(row["fpath"]).astype(np.float32)
            if feat.ndim == 1:
                feat = feat[np.newaxis]
        except Exception:
            feat = np.zeros((1, cfg.FEAT_DIM), np.float32)
        if cfg.USE_PROBE:
            feat = add_probe_channel(feat, row["stem"], "train")
        feat, length = process_feat(feat, cfg.T)
        label = row["label"]
        is_anomaly = 0.0 if label == "Normal" else 1.0
        cat_idx = cfg.CATEGORIES.index(label) if label in cfg.CATEGORIES else 0
        return (torch.tensor(feat), torch.tensor(length),
                torch.tensor(is_anomaly), torch.tensor(cat_idx))


class UCFTestDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path, sep=None, engine="python")
        df.columns = [c.strip() for c in df.columns]
        df["label"] = df["label"].str.strip()
        df["fpath"] = df["path"].apply(fix_path)
        self.df = df
        print(f"  Test clips: {len(df)}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            feat = np.load(row["fpath"]).astype(np.float32)
            if feat.ndim == 1:
                feat = feat[np.newaxis]
        except Exception:
            feat = np.zeros((1, cfg.FEAT_DIM), np.float32)
        if cfg.USE_PROBE:
            feat = add_probe_channel(feat, get_stem(row["path"]), "test")
        feat, length = process_split(feat, cfg.T)
        return torch.tensor(feat), row["label"], torch.tensor(length), get_stem(row["path"])


# ══════════════════════════════════════════════════════════════
# MODEL (your VadCLIP + optional learnable prompt; forward also returns vf = k_t)
# ══════════════════════════════════════════════════════════════
class VADModel(nn.Module):
    def __init__(self):
        super().__init__()
        W = cfg.VISUAL_WIDTH
        self.temporal = Transformer(
            width=W, layers=cfg.VISUAL_LAYERS, heads=cfg.VISUAL_HEAD,
            attn_mask=self._build_attn_mask(cfg.ATTN_WINDOW))
        hw = W // 2
        self.gc1 = GraphConvolution(W, hw, residual=True)
        self.gc2 = GraphConvolution(hw, hw, residual=True)
        self.gc3 = GraphConvolution(W, hw, residual=True)
        self.gc4 = GraphConvolution(hw, hw, residual=True)
        self.disAdj = DistanceAdj()
        self.linear = nn.Linear(W, W)
        self.gelu = QuickGELU()
        self.mlp1 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(W, W * 4)), ("gelu", QuickGELU()), ("c_proj", nn.Linear(W * 4, W))]))
        self.mlp2 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(W, W * 4)), ("gelu", QuickGELU()), ("c_proj", nn.Linear(W * 4, W))]))
        self.classifier = nn.Linear(W, 1)
        if cfg.USE_PROBE:
            self.probe_mlp = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, W))
            nn.init.zeros_(self.probe_mlp[-1].weight)
            nn.init.zeros_(self.probe_mlp[-1].bias)
            self.beta = nn.Parameter(torch.tensor(0.3))      # direct skip: probe logit -> anomaly logit
        self.pos_embed = nn.Embedding(cfg.T, W)
        nn.init.normal_(self.pos_embed.weight, std=0.01)

        import clip as clip_lib
        self.clipmodel, _ = clip_lib.load("ViT-B/16", cfg.DEVICE)
        for p in self.clipmodel.parameters():
            p.requires_grad = False
        if cfg.LEARN_PROMPT:
            self.clipmodel.float()          # fp32 text tower so gradients to the prompt are stable
            self.prompt_embeddings = nn.Embedding(cfg.PROMPT_PREFIX + cfg.PROMPT_POSTFIX, 512)
            nn.init.normal_(self.prompt_embeddings.weight, std=0.02)
        self.dropout = nn.Dropout(0.15)

    def _build_attn_mask(self, attn_window):
        mask = torch.empty(cfg.T, cfg.T).fill_(float('-inf'))
        for i in range(int(cfg.T / attn_window)):
            s = i * attn_window
            e = min(s + attn_window, cfg.T)
            mask[s:e, s:e] = 0
        return mask

    def _adj4(self, x, lengths):
        x2 = x.matmul(x.permute(0, 2, 1))
        x_norm = torch.norm(x, p=2, dim=2, keepdim=True)
        x2 = x2 / (x_norm.matmul(x_norm.permute(0, 2, 1)) + 1e-20)
        output = torch.zeros_like(x2)
        for i in range(len(lengths)):
            L = max(1, min(int(lengths[i]), x2.shape[1]))
            tmp = F.softmax(F.threshold(x2[i, :L, :L], 0.7, 0), dim=1)
            output[i, :L, :L] = tmp
        return output

    def encode_video(self, x, lengths, q=None):
        x = x.float()
        if q is not None:
            x = x + self.probe_mlp(q / 3.0)
        pos = self.pos_embed(torch.arange(cfg.T, device=x.device)).unsqueeze(0)
        x = self.dropout(x + pos)
        x = x.permute(1, 0, 2)
        x, _ = self.temporal((x, None))
        x = x.permute(1, 0, 2)
        adj = self._adj4(x, lengths)
        disadj = self.disAdj(x.shape[0], x.shape[1])
        x1 = self.gelu(self.gc2(self.gelu(self.gc1(x, adj)), adj))
        x2 = self.gelu(self.gc4(self.gelu(self.gc3(x, disadj)), disadj))
        x = self.linear(torch.cat([x1, x2], 2))
        return self.dropout(x)

    def encode_text_fixed(self, text):
        import clip as clip_lib
        with torch.no_grad():
            tokens = clip_lib.tokenize(text).to(cfg.DEVICE)
            feats = F.normalize(self.clipmodel.encode_text(tokens).float(), dim=-1)
        return feats

    def encode_text_learn(self, text):
        """VadCLIP learnable prompt: [SOS] ctx_prefix(10) class-name ctx_postfix(10) [EOS]."""
        import clip as clip_lib
        clip = self.clipmodel
        dev = self.prompt_embeddings.weight.device
        P, Q = cfg.PROMPT_PREFIX, cfg.PROMPT_POSTFIX
        tokens = clip_lib.tokenize(text).to(dev)                       # [C,77]
        with torch.no_grad():
            word = clip.token_embedding(tokens).float()                # [C,77,512]
        C = tokens.shape[0]
        emb = torch.zeros(C, 77, 512, device=dev)
        new_tokens = torch.zeros(C, 77, dtype=torch.long, device=dev)
        lp = self.prompt_embeddings(torch.arange(P + Q, device=dev))
        for i in range(C):
            ind = int(tokens[i].argmax())                              # EOS position
            emb[i, 0] = word[i, 0]
            emb[i, 1:P + 1] = lp[:P]
            emb[i, P + 1:ind + P] = word[i, 1:ind]
            emb[i, ind + P:ind + P + Q] = lp[P:]
            emb[i, ind + P + Q] = word[i, ind]
            new_tokens[i, ind + P + Q] = tokens[i, ind]
        x = emb + clip.positional_embedding.float()
        x = x.permute(1, 0, 2)
        x = clip.transformer(x)
        x = x.permute(1, 0, 2)
        x = clip.ln_final(x).float()
        eot = new_tokens.argmax(dim=-1)
        feats = x[torch.arange(C, device=dev), eot] @ clip.text_projection.float()
        return F.normalize(feats, dim=-1)

    def encode_text(self, text):
        return self.encode_text_learn(text) if cfg.LEARN_PROMPT else self.encode_text_fixed(text)

    def forward(self, visual, lengths, prompt_text):
        q = None
        if cfg.USE_PROBE:                                   # last input channel = Qwen probe logit
            q = visual[..., cfg.FEAT_DIM:cfg.FEAT_DIM + 1].float()
            visual = visual[..., :cfg.FEAT_DIM]
        vf = self.encode_video(visual, lengths, q)
        logits1 = self.classifier(vf + self.mlp2(vf))
        if q is not None:
            logits1 = logits1 + self.beta * q

        text_feat = self.encode_text(prompt_text)
        logits_attn = logits1.permute(0, 2, 1)
        v_attn = logits_attn @ vf
        v_attn = v_attn / (v_attn.norm(dim=-1, keepdim=True) + 1e-8)
        v_attn = v_attn.expand(-1, text_feat.shape[0], -1)
        tf = text_feat.unsqueeze(0).expand(v_attn.shape[0], -1, -1)
        tf = tf + v_attn + self.mlp1(tf + v_attn)

        vf_n = vf / (vf.norm(dim=-1, keepdim=True) + 1e-8)
        tf_n = (tf / (tf.norm(dim=-1, keepdim=True) + 1e-8)).permute(0, 2, 1)
        logits2 = vf_n @ tf_n.type(vf_n.dtype) / 0.07

        scores = torch.sigmoid(logits1.squeeze(-1))
        return scores, logits1, logits2, text_feat, vf


# ══════════════════════════════════════════════════════════════
# LOSSES (VadCLIP: CLAS2 + CLASM + text separation)
# ══════════════════════════════════════════════════════════════
def clas2_loss(logits1, labels_bin, lengths, device):
    B = logits1.shape[0]
    probs = torch.sigmoid(logits1).reshape(B, -1)
    inst = []
    for i in range(B):
        L = max(1, min(int(lengths[i]), probs.shape[1]))
        k = max(1, min(L // 16 + 1, L))
        inst.append(probs[i, :L].topk(k).values.mean().view(1))
    inst = torch.cat(inst)
    return F.binary_cross_entropy(inst, labels_bin.float().to(device))


def clasm_loss(logits2, labels_cls, lengths, device):
    B = logits2.shape[0]
    inst = []
    lbl = (labels_cls / (labels_cls.sum(1, keepdim=True) + 1e-8)).to(device)
    for i in range(B):
        L = max(1, min(int(lengths[i]), logits2.shape[1]))
        k = max(1, min(L // 16 + 1, L))
        tmp, _ = logits2[i, :L].topk(k, dim=0, largest=True)
        inst.append(tmp.mean(0, keepdim=True))
    inst = torch.cat(inst, dim=0)
    return -torch.mean(torch.sum(lbl * F.log_softmax(inst, dim=1), dim=1))


def text_sep_loss(text_feat):
    """normal text feature should be far from every abnormal text feature."""
    normal = text_feat[0]
    abn = text_feat[1:]
    return (abn @ normal).abs().mean()


def get_label_vectors(cat_idxs):
    C = len(cfg.CATEGORIES)
    vecs = torch.zeros(len(cat_idxs), C)
    for i, c in enumerate(cat_idxs):
        vecs[i, int(c)] = 1.0
    return vecs


# ══════════════════════════════════════════════════════════════
# EMA of trainable weights
# ══════════════════════════════════════════════════════════════
class EMA:
    def __init__(self, model, decay):
        self.model, self.decay = model, decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.backup = {}

    @torch.no_grad()
    def update(self):
        for n, p in self.model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def swap_in(self):
        self.backup = {}
        for n, p in self.model.named_parameters():
            if n in self.shadow:
                self.backup[n] = p.detach().clone()
                p.copy_(self.shadow[n])

    @torch.no_grad()
    def swap_out(self):
        for n, p in self.model.named_parameters():
            if n in self.backup:
                p.copy_(self.backup[n])
        self.backup = {}


# ══════════════════════════════════════════════════════════════
# INFERENCE / EVAL / DUMP
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def infer_video(model, chunks, n, prompt_text, device):
    chunks = chunks.float().to(device)
    if chunks.ndim == 2:
        chunks = chunks.unsqueeze(0)
    sc1_l, cat_l, vf_l = [], [], []
    for ci in range(chunks.shape[0]):
        chunk = chunks[ci:ci + 1]
        ln = torch.tensor([min(cfg.T, max(1, n - ci * cfg.T))])
        scores, logits1, logits2, _, vf = model(chunk, ln, prompt_text)
        sm = logits2.softmax(-1)
        sc1_l.append(scores.reshape(-1).cpu().numpy())
        cat_l.append(sm.reshape(-1, sm.shape[-1]).cpu().numpy())
        vf_l.append(vf.reshape(-1, vf.shape[-1]).cpu().numpy())
    sc1 = np.concatenate(sc1_l)[:n]
    cat = np.concatenate(cat_l)[:n]
    vf = np.concatenate(vf_l)[:n]
    sc2 = 1 - cat[:, 0]
    sc = smooth5(0.7 * sc1 + 0.3 * sc2)
    return dict(score=sc.astype(np.float32), sc1=sc1.astype(np.float32),
                cat_probs=cat.astype(np.float32), feat=vf.astype(np.float16))


def match_len(arr, n):
    return arr[:n] if len(arr) > n else np.pad(arr, (0, n - len(arr)), mode='edge')


def evaluate(model, test_loader, device):
    model.eval()
    prompt_text = get_prompt_text()
    gt = np.load(cfg.GT_NPY)
    gt_bin = (gt > 0).astype(int)
    all_scores = []
    for feat, label, length, stem in test_loader:
        out = infer_video(model, feat.squeeze(0), int(length[0]), prompt_text, device)
        all_scores.append(out["score"])
    pred = match_len(np.repeat(np.concatenate(all_scores), cfg.REPEAT), len(gt_bin))
    return float(roc_auc_score(gt_bin, pred))


def save_ckpt(model, path, auc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("clipmodel.")}
    torch.save({"net": sd, "auc": auc}, path)


@torch.no_grad()
def dump_test(model, test_ds, device, out_path):
    model.eval()
    prompt_text = get_prompt_text()
    gt = np.load(cfg.GT_NPY)
    gt_bin = (gt > 0).astype(np.uint8)
    out_list, off = [], 0
    for i in range(len(test_ds)):
        chunks, label, length, stem = test_ds[i]
        n = int(length)
        o = infer_video(model, chunks, n, prompt_text, device)
        g = gt_bin[off:off + n * cfg.REPEAT]
        if len(g) < n * cfg.REPEAT:
            g = np.pad(g, (0, n * cfg.REPEAT - len(g)), mode='edge') if len(g) > 0 else np.zeros(n * cfg.REPEAT, np.uint8)
        off += n * cfg.REPEAT
        gt_seg = (g.reshape(n, cfg.REPEAT).mean(1) >= 0.5).astype(np.uint8)
        o.update(stem=stem, label=str(label), n=n, gt_frames=g, gt_seg=gt_seg)
        out_list.append(o)
    if off != len(gt_bin):
        print(f"[dump] WARNING: sum(n*16)={off} != len(gt)={len(gt_bin)}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(out_list, out_path)
    print(f"[dump] {len(out_list)} videos -> {out_path} | pooled AUC: {dump_auc(out_list):.4f}")


def dump_auc(dump):
    pred = np.concatenate([np.repeat(v["score"], cfg.REPEAT) for v in dump])
    gtc = np.concatenate([v["gt_frames"] for v in dump])
    return float(roc_auc_score(gtc, pred))


# ══════════════════════════════════════════════════════════════
# TRAIN
# ══════════════════════════════════════════════════════════════
def train_one_epoch(epoch, model, normal_loader, anomaly_loader, optimizer, device, ema):
    model.train()
    prompt_text = get_prompt_text()
    tot = {"c2": 0.0, "cm": 0.0, "sep": 0.0}
    steps = 0
    n_iter, a_iter = iter(normal_loader), iter(anomaly_loader)
    for _ in range(min(len(normal_loader), len(anomaly_loader))):
        nf, nlen, nlab, ncat = next(n_iter)
        af, alen, alab, acat = next(a_iter)
        visual = torch.cat([nf, af], 0).float().to(device)
        lengths = torch.cat([nlen, alen], 0).to(device)
        labels = torch.cat([nlab, alab], 0).float().to(device)
        cats = torch.cat([ncat, acat], 0)

        scores, logits1, logits2, text_feat, _ = model(visual, lengths, prompt_text)
        labels_cls = get_label_vectors(cats.cpu()).to(device)
        l_c2 = clas2_loss(logits1, labels, lengths, device)
        l_cm = clasm_loss(logits2, labels_cls, lengths, device)
        l_sep = text_sep_loss(text_feat) if cfg.LAMBDA_SEP > 0 else torch.tensor(0.0, device=device)
        loss = l_c2 + l_cm + cfg.LAMBDA_SEP * l_sep

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        if ema is not None:
            ema.update()

        tot["c2"] += l_c2.item(); tot["cm"] += l_cm.item(); tot["sep"] += float(l_sep)
        steps += 1
    s = max(steps, 1)
    print(f"[Train] Ep {epoch:02d} | C2:{tot['c2']/s:.4f} CM:{tot['cm']/s:.4f} SEP:{tot['sep']/s:.4f} | steps {steps}")


def train_model(model, normal_loader, anomaly_loader, test_loader):
    device = cfg.DEVICE
    is_probe = lambda n: n.startswith("probe_mlp") or n == "beta"
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and not is_probe(n)]
    probe_p = [p for n, p in model.named_parameters() if p.requires_grad and is_probe(n)]
    groups = [{"params": base_p, "lr": cfg.LR}]
    if probe_p:
        groups.append({"params": probe_p, "lr": cfg.LR * cfg.PROBE_LR_MULT})
    optimizer = optim.AdamW(groups, weight_decay=cfg.WEIGHT_DECAY)
    if cfg.RECIPE == "legacy":
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-6)
    else:
        scheduler = MultiStepLR(optimizer, milestones=cfg.MILESTONES, gamma=0.1)
    ema = EMA(model, cfg.EMA) if cfg.EMA > 0 else None

    best_auc, no_improve, last_auc = 0.0, 0, 0.0
    for epoch in range(1, cfg.EPOCHS + 1):
        train_one_epoch(epoch, model, normal_loader, anomaly_loader, optimizer, device, ema)
        if ema is not None:
            ema.swap_in()
        auc = evaluate(model, test_loader, device)
        save_ckpt(model, ckpt_path("last"), auc)
        if auc > best_auc:
            best_auc, no_improve = auc, 0
            save_ckpt(model, ckpt_path("best"), auc)
            mark = " *** best so far ***"
        else:
            no_improve += 1
            mark = ""
        if ema is not None:
            ema.swap_out()
        last_auc = auc
        scheduler.step()
        print(f"[Test] Ep {epoch:02d} | AUC:{auc:.4f} | best:{best_auc:.4f} | lr:{optimizer.param_groups[0]['lr']:.1e}{mark}\n")
        if no_improve >= cfg.PATIENCE:
            print(f"Early stop at epoch {epoch}.")
            break
    print(f"\n[{cfg.TAG}] LAST-epoch AUC (no test selection): {last_auc:.4f} | BEST-epoch AUC: {best_auc:.4f}")


# ══════════════════════════════════════════════════════════════
# ENSEMBLE (average several seeds -> canonical dump for file 2 and 3)
# ══════════════════════════════════════════════════════════════
def ensemble(tags):
    dumps = []
    for t in tags:
        p = dump_path_for(t)
        d = torch.load(p, weights_only=False)
        print(f"  {t}: pooled AUC {dump_auc(d):.4f}")
        dumps.append(d)
    ref = dumps[0]
    for d in dumps[1:]:
        assert len(d) == len(ref) and all(a["stem"] == b["stem"] and a["n"] == b["n"] for a, b in zip(d, ref)), \
            "dumps do not match (different video order or length)"
    out = []
    for i, v in enumerate(ref):
        sc1 = np.mean([d[i]["sc1"] for d in dumps], 0)
        cat = np.mean([d[i]["cat_probs"] for d in dumps], 0)
        o = dict(v)
        o.update(sc1=sc1.astype(np.float32), cat_probs=cat.astype(np.float32),
                 score=smooth5(0.7 * sc1 + 0.3 * (1 - cat[:, 0])).astype(np.float32), n_models=len(dumps))
        out.append(o)
    if os.path.exists(cfg.DUMP_PATH):
        bak = os.path.join(cfg.OUT_DIR, "ucf_stage1_test_dump_legacy_v1.pt")
        if not os.path.exists(bak):
            shutil.copy(cfg.DUMP_PATH, bak)
            print(f"  (old dump backed up -> {bak})")
    torch.save(out, cfg.DUMP_PATH)
    print(f"\n[ensemble of {len(dumps)}] pooled AUC: {dump_auc(out):.4f}  -> {cfg.DUMP_PATH}")
    print("NOTE: file 2 cache (Qwen answers) was made from the OLD scores. After you freeze the final ensemble, "
          "move outputs/ucf_jev_cache away and run the file 2 cache phase again.")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both", choices=["train", "dump", "both", "ensemble"])
    ap.add_argument("--recipe", default="vadclip", choices=["vadclip", "legacy"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tag", default="")
    ap.add_argument("--tags", default="", help="comma list for --mode ensemble")
    ap.add_argument("--ckpt", default="last", choices=["last", "best"], help="which checkpoint to dump")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--ema", type=float, default=None)
    ap.add_argument("--no_prompt_learn", action="store_true")
    ap.add_argument("--probe", default="", help="3f | 9f : use the Qwen probe (file 3) as an input channel")
    args = ap.parse_args()
    apply_recipe(args)
    os.makedirs(cfg.OUT_DIR, exist_ok=True)

    if args.mode == "ensemble":
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        assert len(tags) >= 1, "give --tags a,b,c"
        ensemble(tags)
        return

    seed_all(cfg.SEED)
    print(f"Device: {cfg.DEVICE} | UCF-Crime | recipe={cfg.RECIPE} | tag={cfg.TAG} | seed={cfg.SEED} | "
          f"learn_prompt={cfg.LEARN_PROMPT} | batch={cfg.BATCH_SIZE} lr={cfg.LR} epochs={cfg.EPOCHS} ema={cfg.EMA}")
    test_ds = UCFTestDataset(cfg.TEST_CSV)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    model = VADModel().to(cfg.DEVICE)
    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")

    if args.mode in ("train", "both"):
        normal_ds = UCFTrainDataset(cfg.TRAIN_CSV, normal=True)
        anomaly_ds = UCFTrainDataset(cfg.TRAIN_CSV, normal=False)
        normal_loader = DataLoader(normal_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)
        anomaly_loader = DataLoader(anomaly_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)
        train_model(model, normal_loader, anomaly_loader, test_loader)

    if args.mode in ("dump", "both"):
        p = ckpt_path(args.ckpt)
        ckpt = torch.load(p, map_location=cfg.DEVICE)
        model.load_state_dict(ckpt["net"], strict=False)
        print(f"Loaded {args.ckpt} checkpoint ({p}) AUC={ckpt.get('auc')}")
        dump_test(model, test_ds, cfg.DEVICE, dump_path_for(cfg.TAG))


if __name__ == "__main__":
    main()
