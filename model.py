import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# RMSNorm
# =========================================================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


# =========================================================
# SwiGLU
# =========================================================
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()

        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.silu(self.w1(x)) * self.w2(x)
        x = self.dropout(x)
        return self.w3(x)


# =========================================================
# Rotary Embeddings (RoPE)
# =========================================================
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=4096):
        super().__init__()

        inv_freq = 1.0 / (
            10000
            ** (torch.arange(0, dim, 2).float() / dim)
        )

        t = torch.arange(max_position_embeddings).float()

        freqs = torch.einsum("i,j->ij", t, inv_freq)

        emb = torch.cat((freqs, freqs), dim=-1)

        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    def forward(self, q, k, seq_len):

        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]

        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)

        return q, k


# =========================================================
# Causal Self Attention
# =========================================================
class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        dropout=0.0,
        max_seq_len=4096,
    ):
        super().__init__()

        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.dropout = nn.Dropout(dropout)

        self.rope = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=max_seq_len,
        )

    def forward(
        self,
        x,
        past_kv=None,
        use_cache=False,
    ):
        B, T, C = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(B, T, self.num_heads, self.head_dim)
        k = k.view(B, T, self.num_heads, self.head_dim)
        v = v.view(B, T, self.num_heads, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = self.rope(q, k, T)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        kv_cache = (k, v) if use_cache else None

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        seq_k = k.shape[2]

        mask = torch.triu(
            torch.ones(T, seq_k, device=x.device),
            diagonal=1 + seq_k - T,
        ).bool()

        att = att.masked_fill(mask, float("-inf"))

        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        y = att @ v

        y = y.transpose(1, 2).contiguous()
        y = y.view(B, T, C)

        y = self.out_proj(y)

        return y, kv_cache


# =========================================================
# Transformer Block
# =========================================================
class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        hidden_dim,
        dropout=0.0,
        max_seq_len=4096,
    ):
        super().__init__()

        self.norm1 = RMSNorm(dim)

        self.attn = CausalSelfAttention(
            dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )

        self.norm2 = RMSNorm(dim)

        self.ffn = SwiGLU(
            dim=dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(
        self,
        x,
        past_kv=None,
        use_cache=False,
    ):

        attn_out, kv_cache = self.attn(
            self.norm1(x),
            past_kv=past_kv,
            use_cache=use_cache,
        )

        x = x + attn_out

        x = x + self.ffn(self.norm2(x))

        return x, kv_cache


# =========================================================
# MiniMistral
# =========================================================
class MiniMistral(nn.Module):
    def __init__(
        self,
        vocab_size=32000,
        dim=768,
        num_layers=12,
        num_heads=12,
        hidden_dim=2048,
        max_seq_len=4096,
        dropout=0.1,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.dim = dim
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, dim)

        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            Block(
                dim=dim,
                num_heads=num_heads,
                hidden_dim=hidden_dim,
                dropout=dropout,
                max_seq_len=max_seq_len,
            )
            for _ in range(num_layers)
        ])

        self.norm = RMSNorm(dim)

        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        # weight tying
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids,
        targets=None,
        past_kvs=None,
        use_cache=False,
    ):

        B, T = input_ids.shape

        assert T <= self.max_seq_len

        x = self.tok_emb(input_ids)
        x = self.dropout(x)

        new_kvs = []

        if past_kvs is None:
            past_kvs = [None] * len(self.blocks)

        for block, past_kv in zip(self.blocks, past_kvs):

            x, kv_cache = block(
                x,
                past_kv=past_kv,
                use_cache=use_cache,
            )

            if use_cache:
                new_kvs.append(kv_cache)

        x = self.norm(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return {
            "logits": logits,
            "loss": loss,
            "past_key_values": new_kvs if use_cache else None,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=100,
        temperature=1.0,
        top_k=50,
        eos_token_id=None,
    ):

        self.eval()

        past_kvs = None

        for _ in range(max_new_tokens):

            outputs = self(
                input_ids,
                past_kvs=past_kvs,
                use_cache=True,
            )

            logits = outputs["logits"]
            past_kvs = outputs["past_key_values"]

            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                values, _ = torch.topk(logits, top_k)
                min_values = values[:, -1].unsqueeze(-1)
                logits = torch.where(
                    logits < min_values,
                    torch.full_like(logits, -float("inf")),
                    logits,
                )

            probs = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=1)

            if eos_token_id is not None:
                if (next_token == eos_token_id).all():
                    break

        return input_ids


model = MiniMistral(
    vocab_size=32000,
    dim=512,
    num_layers=8,
    num_heads=8,
    hidden_dim=1536,
    max_seq_len=2048,
)

x = torch.randint(0, 32000, (2, 128))

y = model(x, targets=x)

print(y["loss"])
