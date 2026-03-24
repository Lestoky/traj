import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
import os

from dataset.dataset import CrossModalTrajectoryDataset, collate_fn_cross_modal
from model import TrajectoryQFormerAutoencoder

# ==========================================
# 模块一：分布式环境与 TTE 回归包装类
# ==========================================
def setup_ddp():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return local_rank, global_rank, world_size

class TrajectoryTTEPredictor(nn.Module):
    def __init__(self, qformer_base, freeze_base=False):
        super().__init__()
        self.qformer_base = qformer_base
        self.hidden_dim = qformer_base.hidden_dim
        
        if freeze_base:
            for param in self.qformer_base.parameters():
                param.requires_grad = False
            print("❄️ [Linear Probing]: 基座冻结。")
        else:
            for param in self.qformer_base.parameters():
                param.requires_grad = True
            print("🔥 [GREEN-Aligned Mode]: 解冻基座，端到端全参微调。")
            
        # 严格对齐 GREEN：3层漏斗状 MLP 回归头
        self.tte_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim // 2, self.hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim // 4, 1)
        )
        
    def forward(self, road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask):
        compressed_tokens = self.qformer_base.encode(
            road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask
        )
        global_repr = compressed_tokens.mean(dim=1)
        pred_time = self.tte_head(global_repr).squeeze(-1)
        return pred_time

# ==========================================
# 模块二：训练与验证 (融合防泄露与 GREEN 对齐微操)
# ==========================================
def train_tte_epoch(model, dataloader, optimizer, criterion, local_rank, global_rank, epoch):
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=False) if global_rank == 0 else dataloader
    for batch in pbar:
        road_seq = batch['road_seq'].to(local_rank)
        delta_t = batch['delta_t'].to(local_rank)
        delta_d = batch['delta_d'].to(local_rank)
        inst_speed = batch['inst_speed'].to(local_rank)
        cum_t = batch['cum_t'].to(local_rank)
        cum_d = batch['cum_d'].to(local_rank)
        hour_seq = batch['hour_seq'].to(local_rank)
        road_pad_mask = batch['road_pad_mask'].to(local_rank)
        
        actual_time = cum_t.max(dim=1).values
        
        # 策略 A：绝对零泄露防作弊
        dummy_delta_t = torch.zeros_like(delta_t)
        dummy_cum_t = torch.zeros_like(cum_t)
        dummy_inst_speed = torch.zeros_like(inst_speed)
        
        optimizer.zero_grad()
        
        # 纯 FP32 前向传播，防止半精度溢出
        pred_time = model(
            road_seq, dummy_delta_t, delta_d, dummy_inst_speed, 
            dummy_cum_t, cum_d, hour_seq, road_pad_mask
        )
        
        loss = criterion(pred_time, actual_time)
            
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        if global_rank == 0:
            pbar.set_postfix({'HuberLoss': f"{loss.item():.4f}"})
        
    return total_loss / len(dataloader)

@torch.no_grad()
def valid_tte_epoch(model, dataloader, criterion, local_rank, global_rank, epoch):
    model.eval()
    total_loss, total_mae, total_mape = 0.0, 0.0, 0.0
    total_samples = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Valid]", leave=False) if global_rank == 0 else dataloader
    for batch in pbar:
        road_seq = batch['road_seq'].to(local_rank)
        delta_t = batch['delta_t'].to(local_rank)
        delta_d = batch['delta_d'].to(local_rank)
        inst_speed = batch['inst_speed'].to(local_rank)
        cum_t = batch['cum_t'].to(local_rank)
        cum_d = batch['cum_d'].to(local_rank)
        hour_seq = batch['hour_seq'].to(local_rank)
        road_pad_mask = batch['road_pad_mask'].to(local_rank)
        
        actual_time = cum_t.max(dim=1).values
        
        # 策略 A：防作弊掩码
        dummy_delta_t = torch.zeros_like(delta_t)
        dummy_cum_t = torch.zeros_like(cum_t)
        dummy_inst_speed = torch.zeros_like(inst_speed)
        
        # 纯 FP32 预测
        pred_time = model(
            road_seq, dummy_delta_t, delta_d, dummy_inst_speed, 
            dummy_cum_t, cum_d, hour_seq, road_pad_mask
        )
        
        # 验证集使用 HuberLoss 观察收敛，但不计入最终 SOTA 评价指标
        loss = criterion(pred_time, actual_time)
        total_loss += loss.item()
        
        # 🌟 对齐 GREEN 微操 1：负数暴力截断 (确保物理时间的非负性)
        pred_time = torch.clamp(pred_time, min=0.0)
        
        # 计算 MAE 和 MAPE 累加值
        mae = torch.abs(pred_time - actual_time).sum().item()
        mape = (torch.abs(pred_time - actual_time) / (actual_time + 1e-5)).sum().item()
        
        total_mae += mae
        total_mape += mape
        total_samples += actual_time.size(0)
        
    metrics = torch.tensor([total_loss, total_mae, total_mape, total_samples], dtype=torch.float64, device=local_rank)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    
    global_loss = metrics[0].item() / (len(dataloader) * dist.get_world_size())
    global_mae = metrics[1].item() / metrics[3].item()
    
    # 🌟 对齐 GREEN 微操 2：移除乘 100.0，保持 MAPE 为 Fraction 小数格式
    global_mape = metrics[2].item() / metrics[3].item()
    
    return global_loss, global_mae, global_mape

# ==========================================
# 模块三：主程序流
# ==========================================
def main():
    local_rank, global_rank, world_size = setup_ddp()
    
    BATCH_SIZE_PER_GPU = 32  
    EPOCHS = 30
    LR = 1e-4 * (world_size / 2) # DDP 学习率缩放           
    FREEZE_BASE = False
    
    ROAD_FEAT_PATH = "data/processed/qformer_road_features.pt"
    TRAJ_DATA_PATH = "data/processed/qformer_trajectories.pt"
    TRAIN_INDEX = "data/green/train_index.npy"
    EVAL_INDEX = "data/green/eval_index.npy"
    PRETRAINED_CKPT = "checkpoints/qformer_best_ddp.pth" 
    
    if global_rank == 0:
        print(f"🚀 DDP TTE回归微调启动. World Size: {world_size}")
        print(f"🛡️ [Strict-Eval]: 绝对零泄露 + GREEN 指标截断协议 已激活。")
    
    train_dataset = CrossModalTrajectoryDataset(TRAJ_DATA_PATH, index_npy_path=TRAIN_INDEX)
    valid_dataset = CrossModalTrajectoryDataset(TRAJ_DATA_PATH, index_npy_path=EVAL_INDEX)
    
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=global_rank, shuffle=True)
    valid_sampler = DistributedSampler(valid_dataset, num_replicas=world_size, rank=global_rank, shuffle=False)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE_PER_GPU, 
        sampler=train_sampler, collate_fn=collate_fn_cross_modal, 
        num_workers=4, pin_memory=True
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=BATCH_SIZE_PER_GPU, 
        sampler=valid_sampler, collate_fn=collate_fn_cross_modal, 
        num_workers=4, pin_memory=True
    )

    pretrained_features = torch.load(ROAD_FEAT_PATH, map_location='cpu', weights_only=True)
    model_base = TrajectoryQFormerAutoencoder(pretrained_features=pretrained_features, num_queries=12, hidden_dim=256)
    
    if os.path.exists(PRETRAINED_CKPT):
        state_dict = torch.load(PRETRAINED_CKPT, map_location='cpu')['model_state_dict']
        clean_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model_base.load_state_dict(clean_state_dict, strict=True)
        if global_rank == 0: print("✅ 预训练权重加载成功。")

    model = TrajectoryTTEPredictor(qformer_base=model_base, freeze_base=FREEZE_BASE).to(local_rank)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    
    criterion = nn.SmoothL1Loss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_mae = float('inf')
    for epoch in range(1, EPOCHS + 1):
        train_sampler.set_epoch(epoch)
        
        train_loss = train_tte_epoch(model, train_loader, optimizer, criterion, local_rank, global_rank, epoch)
        val_loss, val_mae, val_mape = valid_tte_epoch(model, valid_loader, criterion, local_rank, global_rank, epoch)
        scheduler.step()
        
        if global_rank == 0:
            # 🌟 注意打印格式的变化：MAPE 现在不再带百分号，直接打印小数
            print(f"Epoch {epoch:02d}/{EPOCHS} | Train Huber: {train_loss:.4f} | "
                  f"Val Huber: {val_loss:.4f}, MAE: {val_mae:.2f} min, MAPE: {val_mape:.4f}")
            
            if val_mae < best_mae:
                best_mae = val_mae
                best_mape = val_mape
                print(f"   🌟 最佳 TTE 模型刷新！(MAE: {best_mae:.2f} min, MAPE: {best_mape:.4f})")

    if global_rank == 0:
        print(f"\n🎯 下游 TTE 回归微调完成。最佳验证 MAE: {best_mae:.2f} 分钟")
        
    dist.destroy_process_group()

if __name__ == "__main__":
    main()