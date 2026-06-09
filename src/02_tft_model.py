"""
02_tft_model.py - Fixed version with correct tensor shapes throughout
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GLU(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, input_dim * 2)

    def forward(self, x):
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.sigmoid(x2) * x1


class GRN(nn.Module):
    """
    Gated Residual Network.
    Works on any shape (..., input_dim) — flattening handled by caller.
    """
    def __init__(self, input_dim, hidden_dim, output_dim,
                 context_dim=None, dropout=0.1):
        super().__init__()
        self.fc1        = nn.Linear(input_dim, hidden_dim)
        self.fc2        = nn.Linear(hidden_dim, hidden_dim)
        self.glu        = GLU(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.layer_norm  = nn.LayerNorm(output_dim)
        self.dropout     = nn.Dropout(dropout)

        self.skip_proj = nn.Linear(input_dim, output_dim) \
            if input_dim != output_dim else None

        self.context_fc = nn.Linear(context_dim, hidden_dim, bias=False) \
            if context_dim is not None else None

    def forward(self, x, context=None):
        # x: (..., input_dim)
        residual = self.skip_proj(x) if self.skip_proj is not None else x

        h = self.fc1(x)
        if context is not None and self.context_fc is not None:
            # context must be same leading dims as x
            h = h + self.context_fc(context)
        h = F.elu(h)
        h = self.fc2(h)
        h = self.glu(h)
        h = self.dropout(h)
        h = self.output_proj(h)
        return self.layer_norm(h + residual)


class VariableSelectionNetwork(nn.Module):
    """
    VSN — learns importance weights over input variables.
    All operations work on flattened (B*T, dim) tensors.
    """
    def __init__(self, n_vars, input_dim, hidden_dim,
                 context_dim=None, dropout=0.1):
        super().__init__()
        self.n_vars     = n_vars
        self.hidden_dim = hidden_dim

        self.var_grns = nn.ModuleList([
            GRN(input_dim, hidden_dim, hidden_dim, dropout=dropout)
            for _ in range(n_vars)
        ])
        self.weight_grn = GRN(
            n_vars * input_dim, hidden_dim, n_vars,
            context_dim=context_dim, dropout=dropout
        )

    def forward(self, x_list, context=None):
        """
        x_list: list of (B, T, input_dim) tensors
        context: (B, hidden_dim) — static context, expanded internally
        Returns: combined (B, T, hidden_dim), weights (B, T, n_vars)
        """
        B, T, D = x_list[0].shape

        # Flatten to (B*T, D)
        flat_list = [x.reshape(B * T, D) for x in x_list]

        # Process each variable
        processed = [grn(xf) for grn, xf in zip(self.var_grns, flat_list)]
        stacked   = torch.stack(processed, dim=1)  # (B*T, n_vars, hidden)

        # Flat concat for weight computation
        flat_all = torch.cat(flat_list, dim=-1)    # (B*T, n_vars*D)

        # Expand context from (B, hidden) → (B*T, hidden)
        ctx_flat = None
        if context is not None:
            ctx_flat = context.unsqueeze(1).expand(-1, T, -1).reshape(B * T, -1)

        weights = self.weight_grn(flat_all, ctx_flat)  # (B*T, n_vars)
        weights = torch.softmax(weights, dim=-1)

        # Weighted sum: (B*T, hidden)
        combined = (stacked * weights.unsqueeze(-1)).sum(dim=1)

        # Restore: (B, T, hidden), (B, T, n_vars)
        return combined.reshape(B, T, -1), weights.reshape(B, T, -1)


class TemporalSelfAttention(nn.Module):
    def __init__(self, hidden_dim, n_heads, dropout=0.1):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads  = n_heads
        self.head_dim = hidden_dim // n_heads
        self.hidden_dim = hidden_dim

        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, self.head_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        Q = self.W_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x).unsqueeze(1).expand(-1, self.n_heads, -1, -1)

        scores  = torch.matmul(Q, K.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = self.dropout(torch.softmax(scores, dim=-1))

        attended = torch.matmul(weights, V).transpose(1, 2).contiguous().view(B, T, D)
        return self.W_o(attended), weights


class TemporalFusionTransformer(nn.Module):
    def __init__(self, n_past, n_future, n_static,
                 hidden_dim=64, n_heads=4, n_lstm_layers=2,
                 dropout=0.1, quantiles=[0.1, 0.5, 0.9],
                 lookback=60, horizon=5):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.quantiles  = quantiles
        self.lookback   = lookback
        self.horizon    = horizon

        # Input projections
        self.past_proj   = nn.ModuleList([nn.Linear(1, hidden_dim) for _ in range(n_past)])
        self.future_proj = nn.ModuleList([nn.Linear(1, hidden_dim) for _ in range(n_future)])

        # Static: first 2 are categorical (sector, mcap), rest continuous
        self.static_emb  = nn.ModuleList([nn.Embedding(10, hidden_dim) for _ in range(2)])
        self.static_proj = nn.ModuleList([nn.Linear(1, hidden_dim)
                                          for _ in range(n_static - 2)])
        self.static_grn  = GRN(hidden_dim * n_static, hidden_dim, hidden_dim, dropout=dropout)

        # VSNs
        self.vsn_past   = VariableSelectionNetwork(n_past,   hidden_dim, hidden_dim,
                                                    context_dim=hidden_dim, dropout=dropout)
        self.vsn_future = VariableSelectionNetwork(n_future, hidden_dim, hidden_dim,
                                                    context_dim=hidden_dim, dropout=dropout)

        # LSTM
        self.lstm_enc = nn.LSTM(hidden_dim, hidden_dim, n_lstm_layers,
                                batch_first=True,
                                dropout=dropout if n_lstm_layers > 1 else 0)
        self.lstm_dec = nn.LSTM(hidden_dim, hidden_dim, n_lstm_layers,
                                batch_first=True,
                                dropout=dropout if n_lstm_layers > 1 else 0)

        # Post-LSTM GRNs
        self.grn_enc = GRN(hidden_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.grn_dec = GRN(hidden_dim, hidden_dim, hidden_dim, dropout=dropout)

        # Static enrichment — operates on (B*T, hidden)
        self.static_enrich = GRN(hidden_dim, hidden_dim, hidden_dim,
                                  context_dim=hidden_dim, dropout=dropout)

        # Attention
        self.attention   = TemporalSelfAttention(hidden_dim, n_heads, dropout)
        self.attn_gate   = nn.Linear(hidden_dim, hidden_dim)
        self.ln_attn     = nn.LayerNorm(hidden_dim)

        # FF
        self.ff_grn      = GRN(hidden_dim, hidden_dim * 4, hidden_dim, dropout=dropout)
        self.ff_gate     = nn.Linear(hidden_dim, hidden_dim)
        self.ln_ff       = nn.LayerNorm(hidden_dim)

        # Output heads
        self.out_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in quantiles])

    def encode_static(self, static):
        B = static.shape[0]
        parts = []
        for i, emb in enumerate(self.static_emb):
            parts.append(emb(static[:, i].long()))
        for j, proj in enumerate(self.static_proj):
            parts.append(proj(static[:, 2 + j].unsqueeze(-1).float()))
        flat = torch.cat(parts, dim=-1)   # (B, hidden * n_static)
        return self.static_grn(flat)      # (B, hidden)

    def forward(self, past, future, static):
        B = past.shape[0]

        # Static context: (B, hidden)
        ctx = self.encode_static(static)

        # Past projections: list of (B, lookback, hidden)
        past_list   = [proj(past[:, :, i:i+1]) for i, proj in enumerate(self.past_proj)]
        future_list = [proj(future[:, :, i:i+1]) for i, proj in enumerate(self.future_proj)]

        # VSN
        past_vsn,   pw = self.vsn_past(past_list,   context=ctx)
        future_vsn, fw = self.vsn_future(future_list, context=ctx)

        # LSTM
        enc_out, (h, c) = self.lstm_enc(past_vsn)
        dec_out, _       = self.lstm_dec(future_vsn, (h, c))

        enc_out = self.grn_enc(enc_out)
        dec_out = self.grn_dec(dec_out)

        # Concatenate: (B, lookback+horizon, hidden)
        temporal = torch.cat([enc_out, dec_out], dim=1)
        T_total  = temporal.shape[1]

        # Static enrichment: flatten → GRN → restore
        ctx_exp  = ctx.unsqueeze(1).expand(-1, T_total, -1).reshape(B * T_total, -1)
        temporal = self.static_enrich(
            temporal.reshape(B * T_total, -1), context=ctx_exp
        ).reshape(B, T_total, -1)

        # Attention
        attn_out, aw = self.attention(temporal)
        attn_gated   = torch.sigmoid(self.attn_gate(attn_out)) * attn_out
        temporal     = self.ln_attn(attn_gated + temporal)

        # FF
        ff_out   = self.ff_grn(temporal)
        ff_gated = torch.sigmoid(self.ff_gate(ff_out)) * ff_out
        temporal = self.ln_ff(ff_gated + temporal)

        # Decoder slice only
        dec_slice = temporal[:, self.lookback:, :]   # (B, horizon, hidden)

        # Quantile predictions
        preds = torch.cat([head(dec_slice) for head in self.out_heads], dim=-1)
        return preds, pw, fw, aw

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class QuantileLoss(nn.Module):
    def __init__(self, quantiles=[0.1, 0.5, 0.9]):
        super().__init__()
        self.quantiles = torch.tensor(quantiles, dtype=torch.float32)

    def forward(self, preds, targets):
        if targets.dim() == 2:
            targets = targets.unsqueeze(-1)
        q   = self.quantiles.to(preds.device)
        e   = targets - preds
        loss = torch.max(q * e, (q - 1) * e)
        return loss.mean()


if __name__ == '__main__':
    B, lookback, horizon = 4, 60, 5
    n_past, n_future, n_static = 15, 4, 3

    model = TemporalFusionTransformer(
        n_past=n_past, n_future=n_future, n_static=n_static,
        hidden_dim=64, n_heads=4, lookback=lookback, horizon=horizon
    )
    print(f"Parameters: {model.count_parameters():,}")

    past   = torch.randn(B, lookback, n_past)
    future = torch.randn(B, horizon,  n_future)
    static = torch.zeros(B, n_static).long()

    preds, pw, fw, aw = model(past, future, static)
    print(f"Output: {preds.shape}")
    assert preds.shape == (B, horizon, 3)
    print("Sanity check passed.")