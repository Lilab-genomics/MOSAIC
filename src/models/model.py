import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class StochasticDepth(nn.Module):

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class PositionalEmbedding(nn.Module):

    def __init__(self, embed_dim, max_len=128, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class TransformerEncoder(nn.Module):

    def __init__(self, embed_dim, num_heads, num_layers, ff_dim, max_len=128, dropout=0.1):
        super().__init__()
        self.pos_embedding = PositionalEmbedding(embed_dim, max_len, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

    def forward(self, src):
        src = self.pos_embedding(src)
        return self.transformer(src)


class MultiScaleLocalEnhancer(nn.Module):

    def __init__(self, dim, kernel_sizes=[3, 5, 7], groups=8, dropout=0.1):
        super().__init__()
        self.kernel_sizes = kernel_sizes

        self.conv_blocks = nn.ModuleList([
            self._build_conv_block(dim, k, groups, dropout)
            for k in kernel_sizes
        ])

        self.fusion_weights = nn.Parameter(torch.ones(len(kernel_sizes)))

        self.output_proj = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def _build_conv_block(self, dim, kernel_size, groups, dropout):
        return nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=groups),
            nn.GELU(),
            nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Conv1d(dim, dim // 8, kernel_size=1),
                nn.ReLU(),
                nn.Conv1d(dim // 8, dim, kernel_size=1),
                nn.Sigmoid()
            ),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)

        features = []
        for block in self.conv_blocks:
            out = block[0](x)
            out = block[1](out)
            se_weight = block[2](out)
            out = out * se_weight
            out = block[3](out)
            features.append(out)

            # 权重归一化融合
        stacked = torch.stack(features, dim=0)
        weights = F.softmax(self.fusion_weights.view(-1, 1, 1, 1), dim=0)
        fused = (stacked * weights).sum(dim=0)

        out = self.output_proj(fused)
        return out.permute(0, 2, 1)


class GateFusion(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, pooled, global_feat):
        x = torch.cat([pooled, global_feat], dim=-1)
        gate = self.gate(x)
        fused = gate * pooled + (1 - gate) * global_feat
        return self.norm(self.dropout(fused))


class AttentionPool(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        attn_weights = self.attention(x)
        return torch.sum(x * attn_weights, dim=1)


class MOSAIC(nn.Module):

    def __init__(self, pre_dim, seq_dim, global_dim, hidden_dim=256, fusion_dim=256,
                 num_transformer_layers=3, dropout=0.3, stochastic_depth=0.1):
        super().__init__()

        self.seq_norm = nn.LayerNorm(seq_dim)
        self.multiscale_conv = MultiScaleLocalEnhancer(seq_dim, dropout=dropout)

        self.transformer = TransformerEncoder(
            embed_dim=hidden_dim * 2,
            num_heads=4,
            num_layers=num_transformer_layers,
            ff_dim=hidden_dim * 4,
            max_len=128,
            dropout=dropout
        )

        self.stochastic_depth = StochasticDepth(stochastic_depth) if stochastic_depth > 0 else nn.Identity()

        self.transformer_projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.pre_projection = nn.Sequential(
            nn.Linear(pre_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.seq_projection = nn.Sequential(
            nn.Linear(seq_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.global_projection = nn.Sequential(
            nn.Linear(global_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.pool = AttentionPool(hidden_dim * 2)
        self.fusion = GateFusion(fusion_dim)

        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 1.5),
            nn.Linear(fusion_dim // 2, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, pre_features, seq_features, global_features):
        if global_features.dim() == 3 and global_features.size(1) == 1:
            global_features = global_features.squeeze(1)

        pre_features = self.pre_projection(pre_features)
        seq_features = self.multiscale_conv(seq_features)
        seq_features = self.seq_projection(seq_features)

        combined = torch.cat([pre_features, seq_features], dim=-1)

        transformer_out = self.transformer(combined)
        transformer_out = self.stochastic_depth(transformer_out)

        pooled = self.pool(transformer_out)

        pooled_proj = self.transformer_projection(pooled)
        global_proj = self.global_projection(global_features)

        fused = self.fusion(pooled_proj, global_proj)
        return self.classifier(fused)
