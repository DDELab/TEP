import torch
from torch import nn

from einops import rearrange
#from einops.layers.torch import Rearrange

# helpers

def posemb_sincos_1d(patches, temperature = 10000, dtype = torch.float32):
    _, n, dim, device, dtype = *patches.shape, patches.device, patches.dtype

    n = torch.arange(n, device = device)
    assert (dim % 2) == 0, 'feature dimension must be multiple of 2 for sincos emb'
    omega = torch.arange(dim // 2, device = device) / (dim // 2 - 1)
    omega = 1. / (temperature ** omega)

    n = n.flatten()[:, None] * omega[None, :]
    pe = torch.cat((n.sin(), n.cos()), dim = 1)
    return pe.type(dtype)

# classes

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
    def __init__(self, dim, heads = 8, dim_head = 64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head *  heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

        self.attend = nn.Softmax(dim = -1)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_out = nn.Linear(inner_dim, dim, bias = False)

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout=dropout),
                FeedForward(dim, mlp_dim, dropout=dropout)
            ]))
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)

class SimpleViT(nn.Module):
    def __init__(self, num_classes=2, dim=512, in_chans=1, pretrained=False, \
                 depth=6, heads=8, mlp_dim=2048, dim_head = 64, dropout=0.1):
        super().__init__()

        #num_patches = seq_len // patch_size
        #patch_dim = channels * patch_size

        #self.to_patch_embedding = nn.Sequential(
        #    Rearrange('b c (n p) -> b n (p c)', p = patch_size),
        #    nn.LayerNorm(patch_dim),
        #    nn.Linear(patch_dim, dim),
        #    nn.LayerNorm(dim),
        #)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.to_latent = nn.Identity()
        self.linear_head = nn.Linear(dim, num_classes)

    ## embeddings are of shape (batch_size, bag_size, emb_size)
    def forward(self, embeddings):
        *_, n, dtype = *embeddings.shape, embeddings.dtype
        x = embeddings

        #x = self.to_patch_embedding(emb)
        #pe = posemb_sincos_1d(x)
        #x = rearrange(x, 'b ... d -> b (...) d') + pe

        #print('1. before transformer', x.shape)
        x = self.transformer(x)
        #print('2. after transformer', x.shape)
        x = x.mean(dim = 1)
        #print('3. after mean', x.shape)

        x = self.to_latent(x)
        #print('4. after latent', x.shape)
        x = self.linear_head(x)
        #print('5. after linear', x.shape)
        return x

if __name__ == '__main__':

    v = SimpleViT(
        num_classes = 2,
        dim = 512,
        depth = 6,
        heads = 8,
        mlp_dim = 1024
    )

    time_series = torch.randn(4, 4, 512)
    logits = v(time_series)
    print(logits.shape)