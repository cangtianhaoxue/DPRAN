"""
DPRAN-EEG Model Code - Strictly follows the document design
Implements the dual-path regulated attention network as described in the document
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Tuple, Dict

# ===================== Strictly document-aligned base modules =====================

class EEGInputModule(nn.Module):
    """
    Strictly follows section 2.1.1 input module
    Converts heterogeneous EEG to standardized tensor, preserving channel position and frequency band information
    """

    def __init__(self, max_channels=64, d_model=240, num_bands=5):
        super().__init__()
        self.max_channels = max_channels
        self.d_model = d_model
        self.num_bands = num_bands
        self.d_band = d_model // num_bands

        self.input_projection = None

        self.channel_pos_encoding = nn.Parameter(
            torch.randn(max_channels, d_model) * 0.1
        )

        self.band_encoding = nn.Parameter(
            torch.randn(num_bands, self.d_band) * 0.1
        )

    def _init_input_projection(self, in_features, device):
        if self.input_projection is None or self.input_projection.in_features != in_features:
            self.input_projection = nn.Linear(in_features, self.d_model).to(device)

    def forward(self, x):
        B, T, C, F = x.shape

        x_flat = x.view(B, T, C * F)

        if self.input_projection is None or self.input_projection.in_features != C * F:
            self._init_input_projection(C * F, x.device)

        H_in = self.input_projection(x_flat)

        channel_enc = self.channel_pos_encoding[:C, :]
        channel_enc = channel_enc.unsqueeze(0).unsqueeze(0)

        H_in_reshaped = H_in.view(B, T, 1, self.d_model)

        H = H_in_reshaped + channel_enc

        H_reshaped = H.view(B, T, C, self.num_bands, self.d_band)

        H_avg = H_reshaped.mean(dim=2)

        band_enc = self.band_encoding.unsqueeze(0).unsqueeze(0)
        H_encoded = H_avg + band_enc

        X = H_encoded.view(B, T, self.d_model)

        return X


class BottomUpPath(nn.Module):
    """
    Strictly follows section 2.1.2 Bottom-Up path
    Implements frequency band adaptive attention and head specialization
    """

    def __init__(self, d_model=240, num_heads=5, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.dropout = nn.Dropout(dropout)

        self.q_proj = nn.ModuleList([
            nn.Linear(self.d_k, self.d_k) for _ in range(num_heads)
        ])
        self.k_proj = nn.ModuleList([
            nn.Linear(self.d_k, self.d_k) for _ in range(num_heads)
        ])
        self.v_proj = nn.ModuleList([
            nn.Linear(self.d_k, self.d_k) for _ in range(num_heads)
        ])

        self.band_gate = nn.Sequential(
            nn.Linear(self.d_k, 64),
            nn.Tanh(),
            nn.Linear(64, 1, bias=False)
        )

        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, X):
        B, T, _ = X.shape

        X_freq = X.view(B, T, self.num_heads, self.d_k)

        attention_outputs = []
        band_features = []

        for f in range(self.num_heads):
            X_f = X_freq[:, :, f, :]

            h_f = X_f.mean(dim=1)
            band_features.append(h_f)

            Q_f = self.q_proj[f](X_f)
            K_f = self.k_proj[f](X_f)
            V_f = self.v_proj[f](X_f)

            scores = torch.matmul(Q_f, K_f.transpose(-2, -1)) / np.sqrt(self.d_k)
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)

            attention_output = torch.matmul(attn_weights, V_f)
            attention_outputs.append(attention_output)

        band_scores = []
        for f in range(self.num_heads):
            score = self.band_gate(band_features[f])
            band_scores.append(score)

        band_scores_tensor = torch.cat(band_scores, dim=1)

        band_weights = F.softmax(band_scores_tensor, dim=1)

        weighted_outputs = []
        for f in range(self.num_heads):
            weight = band_weights[:, f].view(B, 1, 1)
            weighted_output = weight * attention_outputs[f]
            weighted_outputs.append(weighted_output)

        A_bu = torch.cat(weighted_outputs, dim=-1)

        A_bu = self.output_proj(A_bu)

        self.band_weights = band_weights.detach()

        return A_bu


class TopDownPath(nn.Module):
    """
    Strictly follows section 2.1.3 Top-Down path
    Implements identity feature embedding and band preference inference
    """

    def __init__(self, num_subjects, d_model=240, num_bands=5, dropout=0.1):
        super().__init__()
        self.num_subjects = num_subjects
        self.d_model = d_model
        self.num_bands = num_bands
        self.d_band = d_model // num_bands

        self.subject_embedding = nn.Embedding(num_subjects, d_model)

        self.band_preference_net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_bands)
        )

        self.band_bias = nn.Parameter(
            torch.randn(num_bands, d_model) * 0.1
        )

        self.F_bias_proj = nn.Linear(num_bands, d_model)

        self.scale = np.sqrt(self.d_band)

    def forward(self, subject_ids, K_bu, V_bu):
        B, T, _ = K_bu.shape

        if isinstance(subject_ids, int):
            subject_ids = torch.full((B,), subject_ids, dtype=torch.long, device=K_bu.device)

        E_id = self.subject_embedding(subject_ids)

        m_id_raw = self.band_preference_net(E_id)
        m_id = F.softmax(m_id_raw, dim=-1)

        weighted_bias = torch.einsum('bf,fd->bd', m_id, self.band_bias)
        C_td = E_id + weighted_bias

        F_bias = self.F_bias_proj(m_id)

        modulated_query = C_td * F_bias

        modulated_query_reshaped = modulated_query.view(B, self.num_bands, self.d_band)
        K_bu_reshaped = K_bu.view(B, T, self.num_bands, self.d_band)
        V_bu_reshaped = V_bu.view(B, T, self.num_bands, self.d_band)

        attention_outputs = []
        for f in range(self.num_bands):
            Q_f = modulated_query_reshaped[:, f, :].unsqueeze(1)
            K_f = K_bu_reshaped[:, :, f, :]
            V_f = V_bu_reshaped[:, :, f, :]

            scores = torch.matmul(Q_f, K_f.transpose(-2, -1)) / self.scale
            attn_weights = F.softmax(scores, dim=-1)

            attention_output = torch.matmul(attn_weights, V_f)
            attention_outputs.append(attention_output)

        A_td_band = torch.cat(attention_outputs, dim=-1)

        A_td = A_td_band.expand(-1, T, -1)

        self.m_id = m_id.detach()
        self.attention_weights = attn_weights.detach()

        return A_td


class FusionGate(nn.Module):
    """
    Strictly follows section 2.1.4 fusion mechanism
    Implements quality-aware gating based on band stability
    """

    def __init__(self, d_model=240, num_bands=5, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_bands = num_bands
        self.d_band = d_model // num_bands

        self.epsilon = 1e-8

        input_dim = 2 * d_model + num_bands
        self.gate_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        self.band_weights = nn.Parameter(torch.ones(1, 1, d_model))

    def compute_stability_vector(self, X_raw):
        B, T, C, F = X_raw.shape

        mean_per_band = X_raw.mean(dim=(1, 2))
        var_per_band = X_raw.var(dim=(1, 2))

        stability = mean_per_band / torch.sqrt(var_per_band + self.epsilon)

        stability = stability / (stability.max(dim=1, keepdim=True)[0] + self.epsilon)

        return stability

    def forward(self, A_bu, A_td, X_raw, gating_strategy='timewise'):
        B, T, _ = A_bu.shape

        stability_vector = self.compute_stability_vector(X_raw)

        if gating_strategy == 'timewise':
            A_bu_pooled = A_bu.mean(dim=1, keepdim=True)
            A_td_pooled = A_td.mean(dim=1, keepdim=True)

            stability_expanded = stability_vector.unsqueeze(1).expand(B, T, self.num_bands)

            A_bu_time = A_bu.mean(dim=2, keepdim=True).expand(-1, -1, self.d_model)
            A_td_time = A_td.mean(dim=2, keepdim=True).expand(-1, -1, self.d_model)

            gate_input = torch.cat([
                A_bu_time,
                A_td_time,
                stability_expanded
            ], dim=-1)

            g = self.gate_network(gate_input)

            A_bu_modulated = A_bu * self.band_weights
            A_td_modulated = A_td * self.band_weights

            A_final = g * A_td_modulated + (1 - g) * A_bu_modulated

        else:
            A_bu_pooled = A_bu.mean(dim=1)
            A_td_pooled = A_td.mean(dim=1)

            gate_input = torch.cat([
                A_bu_pooled,
                A_td_pooled,
                stability_vector
            ], dim=-1)

            g = self.gate_network(gate_input).unsqueeze(1)

            A_bu_modulated = A_bu * self.band_weights
            A_td_modulated = A_td * self.band_weights

            A_final = g * A_td_modulated + (1 - g) * A_bu_modulated

        self.gating_values = g.detach()

        return A_final


class OutputModule(nn.Module):
    """
    Strictly follows section 2.1.5 output module
    Implements individual identity classification
    """

    def __init__(self, d_model=240, num_subjects=100, hidden_dim=512, dropout_rate=0.3):
        super().__init__()
        self.d_model = d_model
        self.num_subjects = num_subjects

        self.classifier = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_subjects)
        )

    def forward(self, A_final):
        A_bar = A_final.mean(dim=1)

        y_logits = self.classifier(A_bar)

        return y_logits


# ===================== Strictly document-aligned complete model =====================

class DPRANEEGBase(nn.Module):
    """
    DPRAN-EEG Base Model
    Strictly follows section 2.1 design
    """

    def __init__(self, num_subjects, max_channels=64, d_model=240, num_heads=5,
                 hidden_dim=512, dropout_rate=0.1):
        super().__init__()

        self.config = {
            'num_subjects': num_subjects,
            'max_channels': max_channels,
            'd_model': d_model,
            'num_heads': num_heads,
            'hidden_dim': hidden_dim,
            'dropout_rate': dropout_rate
        }

        self.input_module = EEGInputModule(max_channels, d_model)
        self.bottom_up = BottomUpPath(d_model, num_heads, dropout_rate)
        self.top_down = TopDownPath(num_subjects, d_model, dropout=dropout_rate)
        self.fusion_gate = FusionGate(d_model, hidden_dim=128, dropout=dropout_rate)
        self.output_module = OutputModule(d_model, num_subjects, hidden_dim, dropout_rate)

        self.k_projection = nn.Linear(d_model, d_model)
        self.v_projection = nn.Linear(d_model, d_model)

    def forward(self, x_raw, subject_ids):
        X = self.input_module(x_raw)

        A_bu = self.bottom_up(X)

        K_bu = self.k_projection(A_bu)
        V_bu = self.v_projection(A_bu)

        A_td = self.top_down(subject_ids, K_bu, V_bu)

        A_final = self.fusion_gate(A_bu, A_td, x_raw, gating_strategy='timewise')

        y_logits = self.output_module(A_final)

        return y_logits

    def get_attention_weights(self):
        weights = {}

        if hasattr(self.bottom_up, 'band_weights'):
            weights['bottom_up_band_weights'] = self.bottom_up.band_weights

        if hasattr(self.top_down, 'm_id'):
            weights['top_down_band_preferences'] = self.top_down.m_id

        if hasattr(self.top_down, 'attention_weights'):
            weights['top_down_attention'] = self.top_down.attention_weights

        if hasattr(self.fusion_gate, 'gating_values'):
            weights['fusion_gating_values'] = self.fusion_gate.gating_values

        return weights


# ===================== Residual extension variants =====================

class ResidualBlock(nn.Module):
    def __init__(self, module, d_model, dropout=0.1):
        super().__init__()
        self.module = module
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, *args, **kwargs):
        residual = x
        x = self.layer_norm(x)

        if len(args) > 0 or len(kwargs) > 0:
            output = self.module(x, *args, **kwargs)
        else:
            output = self.module(x)

        output = self.dropout(output)
        return output + residual


class DPRANEEGResidual(DPRANEEGBase):
    def __init__(self, num_subjects, max_channels=64, d_model=240, num_heads=5,
                 hidden_dim=512, dropout_rate=0.1, num_bu_layers=2):
        super().__init__(num_subjects, max_channels, d_model, num_heads,
                        hidden_dim, dropout_rate)

        self.variant_type = "residual_extension"

        self.bottom_up_layers = nn.ModuleList()
        for _ in range(num_bu_layers):
            layer = BottomUpPath(d_model, num_heads, dropout_rate)
            residual_layer = ResidualBlock(layer, d_model, dropout_rate)
            self.bottom_up_layers.append(residual_layer)

        self.ffn_residual = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout_rate)
        )
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(self, x_raw, subject_ids):
        X = self.input_module(x_raw)

        A_bu = X
        for layer in self.bottom_up_layers:
            A_bu = layer(A_bu)

        K_bu = self.k_projection(A_bu)
        V_bu = self.v_projection(A_bu)

        A_td = self.top_down(subject_ids, K_bu, V_bu)

        A_final = self.fusion_gate(A_bu, A_td, x_raw, gating_strategy='timewise')

        A_bar = A_final.mean(dim=1)

        ffn_residual = A_bar
        A_bar = self.ffn_norm(A_bar)
        ffn_output = self.ffn_residual(A_bar)
        A_bar = ffn_output + ffn_residual

        y_logits = self.output_module.classifier(A_bar)

        return y_logits


# ===================== Other extension variants =====================

class DPRANEEGDeep(DPRANEEGBase):
    def __init__(self, num_subjects, max_channels=64, d_model=240, num_heads=5,
                 hidden_dim=1024, dropout_rate=0.1):
        super().__init__(num_subjects, max_channels, d_model, num_heads,
                        hidden_dim, dropout_rate)

        self.variant_type = "deep_extension"

        self.output_module.classifier = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_subjects)
        )


class DPRANEEGLite(DPRANEEGBase):
    def __init__(self, num_subjects, max_channels=32, d_model=128, num_heads=4,
                 hidden_dim=256, dropout_rate=0.2):
        super().__init__(num_subjects, max_channels, d_model, num_heads,
                        hidden_dim, dropout_rate)

        self.variant_type = "lite_extension"


# ===================== Export =====================

__all__ = [
    'EEGInputModule',
    'BottomUpPath',
    'TopDownPath',
    'FusionGate',
    'OutputModule',
    'DPRANEEGBase',

    'ResidualBlock',
    'DPRANEEGResidual',
    'DPRANEEGDeep',
    'DPRANEEGLite',
]