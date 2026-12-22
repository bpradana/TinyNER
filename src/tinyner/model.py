import torch
from torch import nn

from .schema import LABELS, transition_masks


class Block(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.depthwise = nn.Conv1d(
            channels, channels, 3, padding=dilation, dilation=dilation, groups=channels
        )
        self.pointwise = nn.Conv1d(channels, channels, 1)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        y = self.pointwise(self.act(self.depthwise(x)))
        return self.act(x + self.dropout(y)) * mask


class ContextAttention(nn.Module):
    """Low-rank, local bidirectional attention; exact 16-token receptive-field extension."""

    def __init__(self, hidden, dim, radius, dropout):
        super().__init__()
        self.radius = radius
        self.scale = dim**-0.5
        self.norm = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * dim)
        self.out = nn.Linear(dim, hidden)
        self.drop = nn.Dropout(dropout)
        # A zero residual preserves the encoder output during warm starts.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, mask):
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        score = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        pos = torch.arange(x.shape[1], device=x.device)
        legal = (pos[:, None] - pos[None, :]).abs() <= self.radius
        score = score.masked_fill(~(legal.unsqueeze(0) & mask.unsqueeze(1)), -10000.0)
        ctx = torch.matmul(score.softmax(-1), v)
        return (x + self.drop(self.out(ctx))) * mask.unsqueeze(-1)


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.byte_embed = nn.Embedding(257, cfg.byte_dim, padding_idx=0)
        self.byte_conv = nn.Conv1d(cfg.byte_dim, cfg.char_dim, 3, padding=1)
        self.ngram_embed = nn.Embedding(cfg.buckets, cfg.subword_dim, padding_idx=0)
        self.proj = nn.Linear(cfg.char_dim + cfg.subword_dim, cfg.hidden)
        self.blocks = nn.ModuleList(Block(cfg.hidden, d, cfg.dropout) for d in cfg.dilations)
        self.head = nn.Linear(cfg.hidden, len(LABELS))
        self.context = (
            ContextAttention(cfg.hidden, cfg.context_dim, cfg.context_radius, cfg.dropout)
            if cfg.context_dim
            else None
        )

    def _encode_bytes(self, byte_ids: torch.Tensor) -> torch.Tensor:
        batch, tokens, width = byte_ids.shape
        # Each token is a separate example for the byte-level convolution.
        flat = byte_ids.reshape(batch * tokens, width)
        embedded = self.byte_embed(flat).transpose(1, 2)
        activations = self.byte_conv(embedded).relu()
        padding = (flat == 0).unsqueeze(1)
        pooled = activations.masked_fill(padding, 0.0).amax(dim=-1)
        return pooled.reshape(batch, tokens, -1)

    def _encode_ngrams(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        present = (ngram_ids != 0).unsqueeze(-1)
        total = (self.ngram_embed(ngram_ids) * present).sum(dim=2)
        return total / present.sum(dim=2).clamp(min=1)

    def forward(self, byte_ids, ngram_ids, mask):
        chars = self._encode_bytes(byte_ids)
        grams = self._encode_ngrams(ngram_ids)
        features = self.proj(torch.cat((chars, grams), dim=-1)).relu()

        # Temporal convolutions expect channels before the sequence dimension.
        channel_mask = mask.unsqueeze(1).to(features.dtype)
        hidden = features.transpose(1, 2) * channel_mask
        for block in self.blocks:
            hidden = block(hidden, channel_mask)

        hidden = hidden.transpose(1, 2)
        if self.context is not None:
            hidden = self.context(hidden, mask)
        return self.head(hidden)


class CRF(nn.Module):
    def __init__(self):
        super().__init__()
        n = len(LABELS)
        self.start = nn.Parameter(torch.zeros(n))
        self.end = nn.Parameter(torch.zeros(n))
        self.transitions = nn.Parameter(torch.zeros(n, n))
        sm, tm = transition_masks()
        self.register_buffer("start_allowed", torch.tensor(sm))
        self.register_buffer("transition_allowed", torch.tensor(tm))

    def partition(self, logits, mask, allowed=None):
        # Finite sentinel avoids undefined gradients from all -inf rows.
        logits = logits.float()
        if allowed is not None:
            logits = logits.masked_fill(~allowed, -10000.0)
        s = self.start.float().masked_fill(~self.start_allowed, -10000.0)
        tr = self.transitions.float().masked_fill(~self.transition_allowed, -10000.0)
        alpha = s + logits[:, 0]
        for i in range(1, logits.shape[1]):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + tr, dim=1) + logits[:, i]
            alpha = torch.where(mask[:, i : i + 1], nxt, alpha)
        return torch.logsumexp(alpha + self.end.float(), dim=1)

    def forward(self, logits, mask, allowed):
        return (self.partition(logits, mask) - self.partition(logits, mask, allowed)).mean()


class TinyNER(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder = Encoder(cfg)
        self.crf = CRF()
