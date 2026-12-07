"""Transformer Encoder Pooler (TEP).

Input : (B, n, d) per-image feature vectors, optional padding mask (B, n), True = padding.
Output: (B,) one unbounded logit per bag; higher = more likely stego. Trained with BCE against
        targets 1 = stego bag, 0 = cover bag, so sigmoid(logit) = P(stego).
"""
import torch
from torch import nn


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x, mask=None):
        b, n, _ = x.shape
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        # (b, n, h*d) -> (b, h, n, d)
        q, k, v = (t.view(b, n, self.heads, -1).transpose(1, 2) for t in (q, k, v))
        dots = (q @ k.transpose(-1, -2)) * self.scale            # (b, h, n, n)
        if mask is not None:                                     # padded images can't be attended to
            dots = dots.masked_fill(mask[:, None, None, :], float("-inf"))
        attn = self.dropout(dots.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([
            nn.ModuleList([Attention(dim, heads, dim_head, dropout),
                           FeedForward(dim, mlp_dim, dropout)])
            for _ in range(depth)
        ])

    def forward(self, x, mask=None):
        for attn, ff in self.layers:
            x = attn(x, mask) + x
            x = ff(x) + x
        return self.norm(x)


class TEP(nn.Module):
    def __init__(self, dim=512, depth=6, heads=8, dim_head=64, mlp_dim=2048,
                 dropout=0.1):
        super().__init__()
        self.config = dict(dim=dim, depth=depth, heads=heads, dim_head=dim_head,
                           mlp_dim=mlp_dim, dropout=dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.linear_head = nn.Linear(dim, 1)

    def forward(self, x, mask=None):
        """x: (B, n, dim). mask: (B, n) bool, True = padding. Not needed for a single bag."""
        x = self.transformer(x, mask)
        if mask is None:
            x = x.mean(dim=1)
        else:                                                    # mean over real images only
            keep = (~mask).unsqueeze(-1).to(x.dtype)
            x = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.linear_head(x).squeeze(-1)                   # (B,) stego logit

    @torch.no_grad()
    def score(self, x, mask=None):
        """Detection statistic per bag (stego logit). Accepts one bag (n, dim) or a batch."""
        if x.dim() == 2:                                         # single bag (n, dim)
            x = x.unsqueeze(0)
        return self.forward(x, mask)


def save_tep(path, model, extra=None):
    torch.save({"model_config": model.config, "state_dict": model.state_dict(),
                "extra": extra or {}}, path)


def load_tep(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = TEP(**ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("extra", {})
