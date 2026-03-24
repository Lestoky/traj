import torch
import torch.nn as nn
import math

class TrajRoPESelfAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, cum_t, cum_d, bearing_rad, pad_mask=None):
        bz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 此处应调用你定义的 Traj-RoPE 应用函数
        # q, k = apply_traj_rope(q, k, cum_t, cum_d, bearing_rad)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if pad_mask is not None:
            mask = pad_mask.unsqueeze(1).unsqueeze(2)
            # 采用当前精度极小值防止 FP16 溢出
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bz, seq_len, self.hidden_dim)
        return self.out_proj(out)

class TrajectoryQFormerAutoencoder(nn.Module):
    def __init__(self, pretrained_features, num_queries=16, hidden_dim=256, num_heads=8, num_layers=4):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        
        self.pretrained_features = nn.Parameter(pretrained_features, requires_grad=False)
        self.road_embedding = nn.Embedding(pretrained_features.size(0), hidden_dim)
        self.feature_proj = nn.Linear(pretrained_features.size(1), hidden_dim) 

        self.delta_t_proj = nn.Linear(1, hidden_dim)
        self.delta_d_proj = nn.Linear(1, hidden_dim)
        self.speed_proj = nn.Linear(1, hidden_dim)
        self.hour_emb = nn.Embedding(24, hidden_dim)

        self.encoder_layers = nn.ModuleList([
            nn.ModuleDict({
                'attn': TrajRoPESelfAttention(hidden_dim, num_heads),
                'ffn': nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim * 4),
                    nn.GELU(),
                    nn.Linear(hidden_dim * 4, hidden_dim)
                ),
                'norm1': nn.LayerNorm(hidden_dim),
                'norm2': nn.LayerNorm(hidden_dim)
            }) for _ in range(num_layers)
        ])

        # 任务预测头
        self.topo_decoder = nn.Linear(hidden_dim, pretrained_features.size(0))
        self.speed_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        # 🌟 全局盲测 ETA 回归头 (适配 256 维)
        self.blind_eta_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def encode(self, road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask):
        bz, seq_len = road_seq.shape
        x = (self.feature_proj(self.pretrained_features[road_seq]) + 
             self.road_embedding(road_seq) + 
             self.delta_t_proj(delta_t.unsqueeze(-1)) + 
             self.delta_d_proj(delta_d.unsqueeze(-1)) + 
             self.speed_proj(inst_speed.unsqueeze(-1)) + 
             self.hour_emb(hour_seq))
        
        bearing_rad = torch.zeros_like(cum_t) # 需接入实际计算逻辑
        for layer in self.encoder_layers:
            x = x + layer['attn'](layer['norm1'](x), cum_t, cum_d, bearing_rad, road_pad_mask)
            x = x + layer['ffn'](layer['norm2'](x))
        return x

    def forward(self, road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask, masked_road_seq=None):
        """
        统一前向传播：一次性完成掩码重构与盲测 ETA 轨道。
        """
        # 轨道 1: 掩码重建 (用于拓扑与速度学习)
        seq_for_recon = masked_road_seq if masked_road_seq is not None else road_seq
        x_recon = self.encode(seq_for_recon, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask)
        logits_topo = self.topo_decoder(x_recon)
        pred_speed = self.speed_head(x_recon).squeeze(-1)

        # 轨道 2: 全局盲测 ETA (强制信息剥夺，仅用空间特征)
        dummy_t, dummy_s = torch.zeros_like(delta_t), torch.zeros_like(inst_speed)
        x_blind = self.encode(road_seq, dummy_t, delta_d, dummy_s, dummy_t, cum_d, hour_seq, road_pad_mask)
        pred_blind_time = self.blind_eta_head(x_blind.mean(dim=1)).squeeze(-1)

        return logits_topo, pred_speed, pred_blind_time