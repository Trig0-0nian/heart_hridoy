"""A small CNN that reads 4 s of heart-band spectrogram and says how likely a murmur is.
Small on purpose: it has to run in a phone browser with no server."""
import random

import numpy as np
import torch
import torch.nn as nn

from . import config as C


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class MurmurCNN(nn.Module):
    def __init__(self, channels=C.CNN_CHANNELS, dropout=C.CNN_DROPOUT):
        super().__init__()
        layers, c_in = [], 1
        for i, c in enumerate(channels):
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            if i < len(channels) - 1:
                layers.append(nn.MaxPool2d(2))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(c_in, 1)

    def forward(self, x):                     # x: (batch, 1, bins, frames)
        h = self.features(x).mean(dim=(2, 3))  # global average over frequency and time
        return self.head(self.drop(h)).squeeze(1)


class SpecBank:
    """All cached spectrograms in one array; each recording is a slice."""

    def __init__(self, specs, rec):
        self.specs = specs
        self.start = rec["spec_start"].values
        self.end = rec["spec_end"].values

    def get(self, i):
        return self.specs[:, self.start[i]:self.end[i]].astype(np.float32)

    def random_crop(self, i, rng):
        s = self.get(i)
        n = s.shape[1]
        out = np.zeros((C.N_BINS, C.WIN_FRAMES), dtype=np.float32)
        if n <= C.WIN_FRAMES:
            out[:, :n] = s
        else:
            st = rng.integers(0, n - C.WIN_FRAMES + 1)
            out[:] = s[:, st:st + C.WIN_FRAMES]
        return out


def augment(batch, rng):
    """SpecAugment-style masking: hide one random band and one random time stretch."""
    for b in batch:
        t = rng.integers(0, C.TIME_MASK + 1)
        t0 = rng.integers(0, C.WIN_FRAMES - t + 1)
        b[:, t0:t0 + t] = 0.0
        f = rng.integers(0, C.FREQ_MASK + 1)
        f0 = rng.integers(0, C.N_BINS - f + 1)
        b[f0:f0 + f, :] = 0.0
    return batch


def pick_device(name="auto"):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def train_cnn(bank, idx, labels, seed, epochs=C.EPOCHS, log=print, device="cpu"):
    """Train on recordings `idx` (indices into bank) with 0/1 `labels`.
    My reported numbers come from CPU training; a GPU gives the same recipe but not bit-identical weights."""
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = MurmurCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    steps_per_epoch = int(np.ceil(len(idx) * C.CROPS_PER_REC / C.BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=C.LR, total_steps=epochs * steps_per_epoch)
    labels = np.asarray(labels, dtype=np.float32)
    pos_weight = torch.tensor((labels == 0).sum() / max((labels == 1).sum(), 1), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for ep in range(epochs):
        model.train()
        order = np.repeat(np.arange(len(idx)), C.CROPS_PER_REC)
        rng.shuffle(order)
        total = 0.0
        for s in range(0, len(order), C.BATCH):
            sel = order[s:s + C.BATCH]
            x = np.stack([bank.random_crop(idx[j], rng) for j in sel])
            x = torch.from_numpy(augment(x, rng)[:, None]).to(device)
            y = torch.from_numpy(labels[sel]).to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(sel)
        if (ep + 1) % 10 == 0 or ep == 0:
            log(f"    epoch {ep + 1:2d}/{epochs}  loss {total / len(order):.4f}")
    model.eval()
    return model.cpu()


@torch.no_grad()
def recording_scores(model, bank, idx, batch=256):
    """Murmur probability per recording = mean over its overlapping 4 s windows."""
    from .dsp import windows
    model.eval()
    out = []
    for i in idx:
        w = torch.from_numpy(windows(bank.get(i))[:, None])
        p = torch.cat([torch.sigmoid(model(w[s:s + batch])) for s in range(0, len(w), batch)])
        out.append(float(p.mean()))
    return np.array(out)
