import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """正余弦绝对位置编码"""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()  # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :].to(x.device)


class MultiHeadAttention(nn.Module):
    """多头注意力机制"""
    def __init__(self, d_model: int, n_heads: int, attn_dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(attn_dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = q.size(0)
        q_len = q.size(1)
        k_len = k.size(1)


        q = self.q_proj(q).view(B, q_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(k).view(B, k_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(v).view(B, k_len, self.n_heads, self.d_k).transpose(1, 2)  # (B, heads, k_len, d_k)

        # 点积
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            mask_bool = mask.to(torch.bool)
            attn_scores = attn_scores.masked_fill(~mask_bool, float("-1e4"))

        attn = F.softmax(attn_scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, q_len, self.d_model)
        return self.out_proj(out)


class FFN(nn.Module):

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, activation=F.relu):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class EncoderLayer(nn.Module):
    """单层 Encoder: MHA -> Add&Norm -> FFN -> Add&Norm"""
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, attn_dropout=0.1,
                 use_residual=True, use_layernorm=True, use_FFN=True):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, attn_dropout=attn_dropout)
        self.ffn = FFN(d_model, d_ff, dropout=dropout) if use_FFN else None
        self.norm1 = nn.LayerNorm(d_model) if use_layernorm else nn.Identity()
        self.norm2 = nn.LayerNorm(d_model) if use_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.use_residual = use_residual
        self.use_FFN = use_FFN

    def forward(self, x, src_mask=None):

        attn_out = self.attn(x, x, x, mask=src_mask)
        if self.use_residual:
            x = x + self.dropout(attn_out)
        else:
            x = self.dropout(attn_out)
        x = self.norm1(x)

        if self.use_FFN:
            ffn_out = self.ffn(x)
            if self.use_residual:
                x = x + self.dropout(ffn_out)
            else:
                x = self.dropout(ffn_out)
            x = self.norm2(x)
        return x


class DecoderLayer(nn.Module):
    """单层 Decoder: self-attn -> cross-attn -> FFN"""
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, attn_dropout=0.1,
                 use_residual=True, use_layernorm=True, use_FFN=True):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, attn_dropout=attn_dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, attn_dropout=attn_dropout)
        self.ffn = FFN(d_model, d_ff, dropout=dropout) if use_FFN else None
        self.norm1 = nn.LayerNorm(d_model) if use_layernorm else nn.Identity()
        self.norm2 = nn.LayerNorm(d_model) if use_layernorm else nn.Identity()
        self.norm3 = nn.LayerNorm(d_model) if use_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.use_residual = use_residual
        self.use_FFN = use_FFN

    def forward(self, x, enc_out, trg_mask=None, mem_mask=None):
        self_attn_out = self.self_attn(x, x, x, mask=trg_mask)
        if self.use_residual:
            x = x + self.dropout(self_attn_out)
        else:
            x = self.dropout(self_attn_out)
        x = self.norm1(x)

        cross_attn_out = self.cross_attn(x, enc_out, enc_out, mask=mem_mask)
        if self.use_residual:
            x = x + self.dropout(cross_attn_out)
        else:
            x = self.dropout(cross_attn_out)
        x = self.norm2(x)

        if self.use_FFN:
            ffn_out = self.ffn(x)
            if self.use_residual:
                x = x + self.dropout(ffn_out)
            else:
                x = self.dropout(ffn_out)
            x = self.norm3(x)
        return x


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, d_ff: int, n_layers: int,
                 max_len: int = 512, dropout: float = 0.1, use_residual: bool = True, use_posenc : bool = True, use_layernorm: bool = True, use_FFN: bool = True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout=dropout, use_residual=use_residual, use_layernorm=use_layernorm, use_FFN = use_FFN)
             for _ in range(n_layers)])
        self.use_posenc = use_posenc
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.embedding.weight, mean=0, std=0.02)

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # embedding 初始值较小，防止位置编码对结果影响较大，进行放缩
        x = self.embedding(src) * math.sqrt(self.embedding.embedding_dim)
        if self.use_posenc:
            x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, d_ff: int, n_layers: int,
                 max_len: int = 512, dropout: float = 0.1, use_residual: bool = True, use_posenc: bool = True, use_layernorm: bool = True, use_FFN: bool = True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout=dropout, use_residual=use_residual, use_layernorm=use_layernorm, use_FFN = use_FFN)
             for _ in range(n_layers)])
        self.out_proj = nn.Linear(d_model, vocab_size)
        self.use_posenc = use_posenc
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.embedding.weight, mean=0, std=0.02)
        nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(self, trg: torch.Tensor, enc_out: torch.Tensor,
                trg_mask: Optional[torch.Tensor] = None,
                mem_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embedding(trg) * math.sqrt(self.embedding.embedding_dim)
        if self.use_posenc:
            x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x, enc_out, trg_mask=trg_mask, mem_mask=mem_mask)
        logits = self.out_proj(x)
        return logits


class Transformer(nn.Module):
    def __init__(self, src_vocab: int, trg_vocab: int, d_model: int = 256, n_heads: int = 8,
                 d_ff: int = 1024, enc_layers: int = 4, dec_layers: int = 4,
                 max_len: int = 512, dropout: float = 0.1, use_residual: bool = True, use_posenc: bool = True, use_layernorm: bool = True, use_FFN: bool = True):
        super().__init__()
        self.encoder = Encoder(src_vocab, d_model, n_heads, d_ff, enc_layers, max_len, dropout, use_residual, use_posenc, use_layernorm, use_FFN)
        self.decoder = Decoder(trg_vocab, d_model, n_heads, d_ff, dec_layers, max_len, dropout, use_residual, use_posenc, use_layernorm, use_FFN)

    @staticmethod
    def make_pad_mask(seq: torch.Tensor, pad: int) -> torch.Tensor:
        return (seq != pad).unsqueeze(1).unsqueeze(2)  # bool

    @staticmethod
    def make_trg_mask(trg: torch.Tensor, pad: int) -> torch.Tensor:
        B, T = trg.size()
        pad_mask = (trg != pad).unsqueeze(1).unsqueeze(2)  # (B,1,1,T)
        causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=trg.device))  # (T, T)
        causal = causal.unsqueeze(0).unsqueeze(1)  # (1,1,T,T)
        return pad_mask & causal  # broadcast -> (B,1,T,T)

    def forward(self, src: torch.Tensor, trg: torch.Tensor, pad: int = 0) -> torch.Tensor:
        s_mask = self.make_pad_mask(src, pad)  # (B,1,1,S)
        t_mask = self.make_trg_mask(trg, pad)  # (B,1,T,T)
        enc = self.encoder(src, s_mask)
        logits = self.decoder(trg, enc, trg_mask=t_mask, mem_mask=s_mask)
        return logits