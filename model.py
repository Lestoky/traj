import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ==========================================
# 模块一：宏观物理引擎 (Traj-RoPE 连续旋转位置编码)
# ==========================================
class ContinuousTrajRoPE(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__()
        self.dim = dim
        self.base = base
        # 严格遵守偶数维度切分进行复平面旋转
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x, cum_vals):
        cum_vals = cum_vals.unsqueeze(1).unsqueeze(-1)
        freqs = cum_vals * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        return (x * cos) + (self._rotate_half(x) * sin)

    def _rotate_half(self, x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

class TrajRoPESelfAttention(nn.Module):
    def __init__(self, d_model=256, nhead=8):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead  # 32
        
        # 🌟 核心升级 1：压缩物理维度，释放 Content 容量 (32维中，物理占12维，语义占20维)
        self.rope_dim = 4
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        # 🌟 核心升级 2：为不同物理量纲定制 Base 衰减底数
        self.rope_dist = ContinuousTrajRoPE(dim=self.rope_dim, base=100.0)    # 适配 0~50km
        self.rope_time = ContinuousTrajRoPE(dim=self.rope_dim, base=300.0)    # 适配 0~150min
        self.rope_angle = ContinuousTrajRoPE(dim=self.rope_dim, base=5.0)     # 适配 0~6.28rad

    def forward(self, x, cum_t, cum_d, bearing_rad, pad_mask):
        Batch, Seq_Len, _ = x.shape
        q = self.q_proj(x).view(Batch, Seq_Len, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(Batch, Seq_Len, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(Batch, Seq_Len, self.nhead, self.head_dim).transpose(1, 2)
        
        r_dim = self.rope_dim
        
        # 🌟 核心升级 3：非对称切片，保证物理特征独立正交
        q_dist = q[..., 0 : r_dim]
        q_time = q[..., r_dim : 2 * r_dim]
        q_angle = q[..., 2 * r_dim : 3 * r_dim]
        q_content = q[..., 3 * r_dim :]  # 剩余 20 维全量保留给语义

        k_dist = k[..., 0 : r_dim]
        k_time = k[..., r_dim : 2 * r_dim]
        k_angle = k[..., 2 * r_dim : 3 * r_dim]
        k_content = k[..., 3 * r_dim :]
        
        # 独立物理空间旋转
        q_dist_rot, k_dist_rot = self.rope_dist(q_dist, cum_d), self.rope_dist(k_dist, cum_d)
        q_time_rot, k_time_rot = self.rope_time(q_time, cum_t), self.rope_time(k_time, cum_t)
        q_angle_rot, k_angle_rot = self.rope_angle(q_angle, bearing_rad), self.rope_angle(k_angle, bearing_rad)
        
        # 重组 32 维向量 (仅仅 Q 和 K 被旋转，V 保持纯净语义)
        q_rotated = torch.cat([q_dist_rot, q_time_rot, q_angle_rot, q_content], dim=-1)
        k_rotated = torch.cat([k_dist_rot, k_time_rot, k_angle_rot, k_content], dim=-1)
        
        scores = torch.matmul(q_rotated, k_rotated.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if pad_mask is not None:
            mask = pad_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask, -1e9)
            
        attn_weights = F.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, v) 
        out = out.transpose(1, 2).contiguous().view(Batch, Seq_Len, self.d_model)
        return self.out_proj(out)

class TrajEncoderLayer(nn.Module):
    def __init__(self, d_model=256, nhead=8, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.self_attn = TrajRoPESelfAttention(d_model, nhead)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, cum_t, cum_d, bearing_rad, pad_mask):
        nx = self.norm1(x)
        attn_out = self.self_attn(nx, cum_t, cum_d, bearing_rad, pad_mask)
        x = x + self.dropout1(attn_out)
        nx = self.norm2(x)
        ff_out = self.linear2(self.dropout(F.gelu(self.linear1(nx))))
        x = x + self.dropout2(ff_out)
        return x

# ==========================================
# 模块二：核心时空三叉戟基座 (Time-Space Trident Q-Former)
# ==========================================
class TrajectoryQFormerAutoencoder(nn.Module):
    def __init__(self, pretrained_features, num_queries=12, hidden_dim=256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.vocab_size = pretrained_features.shape[0]
        
        # 嵌入层
        self.road_embed = nn.Embedding.from_pretrained(pretrained_features, freeze=True)
        self.static_proj = nn.Linear(pretrained_features.shape[1], hidden_dim)
        self.dynamic_proj = nn.Sequential(nn.Linear(3, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, hidden_dim))
        self.hour_embed = nn.Embedding(24, hidden_dim) 
        
        # 时空特征编码器
        self.traj_encoders = nn.ModuleList([TrajEncoderLayer(d_model=hidden_dim, nhead=8) for _ in range(2)])
        
        # Q-Former 压缩器
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, hidden_dim))
        qformer_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=8, batch_first=True)
        self.qformer = nn.TransformerDecoder(qformer_layer, num_layers=3)
        
        # 任务头：拓扑重建 (Topo) 与 速度预测 (Speed)
        topo_decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=8, batch_first=True)
        self.topo_decoder = nn.TransformerDecoder(topo_decoder_layer, num_layers=2)
        self.lm_head = nn.Linear(hidden_dim, self.vocab_size)
        self.ce_criterion = nn.CrossEntropyLoss(ignore_index=0) 
        
        self.speed_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))
        self.mse_criterion = nn.MSELoss(reduction='none')
        
        # 🌟 核心升级 4：彻底移除了 GPS 和 ETA 相关的网络结构与 Loss

    def encode(self, road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask):
        """下游任务调用的纯净编码流（无 Mask 与噪声）"""
        pad_mask = road_pad_mask
        batch_size = road_seq.size(0)
        
        raw_static = self.road_embed(road_seq) 
        bearing_rad = raw_static[:, :, 3] * 2 * math.pi 
        static_embeds = self.static_proj(raw_static) 
        
        dynamics = torch.stack([delta_t, delta_d, inst_speed], dim=-1)
        dynamic_embeds = self.dynamic_proj(dynamics)
        time_of_day_embeds = self.hour_embed(hour_seq)
        
        contextualized_features = static_embeds + dynamic_embeds + time_of_day_embeds
        for encoder in self.traj_encoders:
            contextualized_features = encoder(contextualized_features, cum_t, cum_d, bearing_rad, pad_mask)
            
        compressed_tokens = self.qformer(
            tgt=self.query_tokens.expand(batch_size, -1, -1), 
            memory=contextualized_features,
            memory_key_padding_mask=pad_mask
        )
        return compressed_tokens

    def forward(self, road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask, **kwargs):
        """预训练前向传播流 (动态加噪与掩蔽)"""
        pad_mask = road_pad_mask 
        batch_size, seq_len = road_seq.size()
        device = road_seq.device
        
        # 🌟 核心升级 5：连续片段遮蔽 (Span Masking)，增加任务难度
        # 先以 5% 的概率生成种子 Mask 节点
        prob_matrix = torch.full(road_seq.shape, 0.05, device=device)
        prob_matrix.masked_fill_(road_seq == 0, 0.0) 
        seed_mask = torch.bernoulli(prob_matrix).bool()
        
        # 利用逻辑或运算，将种子节点向后膨胀 1~2 个位置，形成长度为 1~3 的连续 Mask 片段
        mask_indices = seed_mask.clone()
        mask_indices[:, 1:] |= seed_mask[:, :-1]
        mask_indices[:, 2:] |= seed_mask[:, :-2]
        mask_indices.masked_fill_(road_seq == 0, False) # 保护 Padding
        
        # 执行路网遮蔽
        masked_road_seq = road_seq.clone()
        masked_road_seq[mask_indices] = 1 
        
        # 彻底阻断动态特征的局部数据泄露
        masked_inst_speed = inst_speed.clone()
        masked_inst_speed[mask_indices] = 0.0 
        masked_delta_t = delta_t.clone()
        masked_delta_t[mask_indices] = 0.0
        masked_delta_d = delta_d.clone()
        masked_delta_d[mask_indices] = 0.0
        
        raw_static = self.road_embed(masked_road_seq) 
        bearing_rad = raw_static[:, :, 3] * 2 * math.pi 
        static_embeds = self.static_proj(raw_static) 
        
        dynamics = torch.stack([masked_delta_t, masked_delta_d, masked_inst_speed], dim=-1)
        dynamic_embeds = self.dynamic_proj(dynamics)
        time_of_day_embeds = self.hour_embed(hour_seq)
        
        # 🌟 核心升级 6：动态切断 RoPE 的物理指纹泄露 (注入高斯噪音)
        masked_cum_d = cum_d.clone()
        masked_cum_t = cum_t.clone()
        noise_d = (torch.rand_like(masked_cum_d) - 0.5) * 1.0  # -0.5km 到 0.5km
        noise_t = (torch.rand_like(masked_cum_t) - 0.5) * 4.0  # -2min 到 2min
        masked_cum_d[mask_indices] += noise_d[mask_indices]
        masked_cum_t[mask_indices] += noise_t[mask_indices]
        
        contextualized_features = static_embeds + dynamic_embeds + time_of_day_embeds
        for encoder in self.traj_encoders:
            # 传入加噪后的连续物理量，迫使模型学习深层特征
            contextualized_features = encoder(contextualized_features, masked_cum_t, masked_cum_d, bearing_rad, pad_mask)
            
        compressed_tokens = self.qformer(
            tgt=self.query_tokens.expand(batch_size, -1, -1), 
            memory=contextualized_features,
            memory_key_padding_mask=pad_mask
        )
        
        # ====== 任务一：拓扑重建 (Masked Road Network Modeling) ======
        sos_tokens = torch.full((batch_size, 1), 2, dtype=torch.long, device=device)
        dec_input_seq = torch.cat([sos_tokens, masked_road_seq[:, :-1]], dim=1)
        dec_input_emb = self.static_proj(self.road_embed(dec_input_seq))
        
        road_tgt_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)
        decoded_topo_features = self.topo_decoder(tgt=dec_input_emb, memory=compressed_tokens, tgt_mask=road_tgt_mask, tgt_key_padding_mask=pad_mask)
        
        pred_road_logits = self.lm_head(decoded_topo_features)
        
        # MLM 损失计算坍缩修复：仅对被 Mask 的 Token 计算 Loss
        target_road_seq = road_seq.clone()
        target_road_seq[~mask_indices] = 0 
        loss_topo = self.ce_criterion(pred_road_logits.view(-1, self.vocab_size), target_road_seq.view(-1))
        
        # ====== 任务二：瞬时速度预测 (Instantaneous Speed Prediction) ======
        pred_speed = self.speed_head(decoded_topo_features).squeeze(-1)
        valid_road_mask = (road_seq != 0) 
        loss_speed_matrix = self.mse_criterion(pred_speed, inst_speed)
        loss_speed = (loss_speed_matrix * valid_road_mask).sum() / max(valid_road_mask.sum().item(), 1)
        
        # ====== 最终自监督 Loss ======
        loss = 1.0 * loss_topo + 1.0 * loss_speed
        
        return loss, loss_topo, loss_speed, compressed_tokens