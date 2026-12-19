"""A learned embedding head on top of frozen backbone descriptors.

Fine-tuning a ResNet-50 end to end is out of reach on a CPU, but most of what metric
learning buys on top of ImageNet features is a better *projection* of them, and
that can be trained on cached descriptors in minutes. The head is a linear map to
``dim`` dimensions followed by L2 normalisation.

Two losses, both proxy-based (one learnable vector per training class):

* Proxy-Anchor (Kim et al., 2020), α = 32, δ = 0.1 as in the paper, proxies with a
  100x larger learning rate.
* Normalised softmax (Zhai & Wu, 2019, "Classification is a strong baseline"): cosine
  softmax with temperature 0.05, and LayerNorm without affine parameters on the input.

The input "views" are augmented crops of the training images (several per image),
extracted once by ``extractor.extract(views=K)``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..metrics import evaluate_retrieval

log = logging.getLogger(__name__)


class EmbeddingHead(nn.Module):
    def __init__(self, in_dim: int, dim: int = 512, layer_norm: bool = False) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, elementwise_affine=False) if layer_norm else nn.Identity()
        self.proj = nn.Linear(in_dim, dim)
        nn.init.orthogonal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(self.norm(x)), dim=-1)


class ProxyAnchorLoss(nn.Module):
    def __init__(self, num_classes: int, dim: int, alpha: float = 32.0, delta: float = 0.1) -> None:
        super().__init__()
        self.proxies = nn.Parameter(torch.randn(num_classes, dim) / dim**0.5)
        self.alpha, self.delta = alpha, delta

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        sim = emb @ F.normalize(self.proxies, dim=-1).T  # (B, C)
        pos = F.one_hot(labels, self.proxies.shape[0]).bool()
        # log(1 + sum exp) over the positives / negatives of each proxy, i.e. softplus(logsumexp(.))
        pos_term = torch.where(pos, -self.alpha * (sim - self.delta), torch.full_like(sim, -torch.inf))
        neg_term = torch.where(~pos, self.alpha * (sim + self.delta), torch.full_like(sim, -torch.inf))
        with_pos = pos.any(dim=0)
        pos_loss = F.softplus(torch.logsumexp(pos_term[:, with_pos], dim=0)).sum() / with_pos.sum().clamp(min=1)
        neg_loss = F.softplus(torch.logsumexp(neg_term, dim=0)).sum() / self.proxies.shape[0]
        return pos_loss + neg_loss


class NormSoftmaxLoss(nn.Module):
    def __init__(self, num_classes: int, dim: int, temperature: float = 0.05) -> None:
        super().__init__()
        self.proxies = nn.Parameter(torch.randn(num_classes, dim) / dim**0.5)
        self.temperature = temperature

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = emb @ F.normalize(self.proxies, dim=-1).T / self.temperature
        return F.cross_entropy(logits, labels)


@dataclass
class HeadConfig:
    loss: str = "proxy_anchor"  # or "norm_softmax"
    dim: int = 512
    epochs: int = 40
    batch_size: int = 180
    lr: float = 1e-3
    proxy_lr_mult: float = 100.0
    weight_decay: float = 1e-4
    seed: int = 0
    history: list[dict] = field(default_factory=list)


def _encode(head: EmbeddingHead, x: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        return head(torch.from_numpy(x)).numpy()


def train_head(
    x: np.ndarray, y: np.ndarray, val_x: np.ndarray | None, val_y: np.ndarray | None, cfg: HeadConfig
) -> tuple[EmbeddingHead, HeadConfig]:
    """Train on (x, y); if a validation set is given, keep the epoch with the best val MAP@R."""
    torch.manual_seed(cfg.seed)
    classes, y_idx = np.unique(y, return_inverse=True)
    head = EmbeddingHead(x.shape[1], cfg.dim, layer_norm=cfg.loss == "norm_softmax")
    if cfg.loss == "proxy_anchor":
        criterion: nn.Module = ProxyAnchorLoss(len(classes), cfg.dim)
    elif cfg.loss == "norm_softmax":
        criterion = NormSoftmaxLoss(len(classes), cfg.dim)
    else:
        raise ValueError(f"unknown loss {cfg.loss!r}")
    opt = torch.optim.AdamW(
        [
            {"params": head.parameters(), "lr": cfg.lr},
            {"params": criterion.parameters(), "lr": cfg.lr * cfg.proxy_lr_mult},
        ],
        weight_decay=cfg.weight_decay,
    )
    steps = cfg.epochs * int(np.ceil(len(x) / cfg.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[cfg.lr, cfg.lr * cfg.proxy_lr_mult], total_steps=steps, pct_start=0.1
    )
    xt, yt = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y_idx)
    gen = torch.Generator().manual_seed(cfg.seed)
    best_state, best = None, -1.0
    cfg.history = []
    for epoch in range(cfg.epochs):
        head.train()
        perm = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for s in range(0, len(perm), cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            loss = criterion(head(xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(idx)
        record = {"epoch": epoch, "loss": total / len(xt)}
        if val_x is not None and val_y is not None:
            head.eval()
            record.update(evaluate_retrieval(_encode(head, val_x), val_y))
            if record["MAP@R"] > best:
                best = record["MAP@R"]
                best_state = {k: v.clone() for k, v in head.state_dict().items()}
        cfg.history.append(record)
        log.info("head epoch %d: %s", epoch, {k: round(v, 4) for k, v in record.items()})
    if best_state is not None:
        head.load_state_dict(best_state)
    return head.eval(), cfg


def apply_head(head: EmbeddingHead, x: np.ndarray) -> np.ndarray:
    return _encode(head.eval(), x.astype(np.float32))
