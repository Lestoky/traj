import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
import os
import numpy as np

# 🌟 确保这里的文件名是你重命名后、没有冲突的文件
from dataset.dataset import CrossModalTrajectoryDataset, collate_fn_cross_modal
from model import TrajectoryQFormerAutoencoder

# ==========================================
# 分布式辅助函数
# ==========================================
def setup_ddp():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return local_rank, global_rank, world_size

def cleanup_ddp():
    dist.destroy_process_group()

def reduce_tensor(tensor, world_size):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= world_size
    return rt

# ==========================================
# 训练与验证核心逻辑 (纯 FP32)
# ==========================================
def train_epoch(model, dataloader, optimizer, local_rank, global_rank, epoch):
    model.train()
    total_loss, total_topo_loss, total_speed_loss = 0.0, 0.0, 0.0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=False) if global_rank == 0 else dataloader
    
    for batch in pbar:
        # 数据精确推入对应的物理显卡
        road_seq = batch['road_seq'].to(local_rank)
        delta_t = batch['delta_t'].to(local_rank)
        delta_d = batch['delta_d'].to(local_rank)
        inst_speed = batch['inst_speed'].to(local_rank)
        cum_t = batch['cum_t'].to(local_rank)
        cum_d = batch['cum_d'].to(local_rank)
        hour_seq = batch['hour_seq'].to(local_rank)
        road_pad_mask = batch['road_pad_mask'].to(local_rank)
        
        optimizer.zero_grad()
        
        # 🌟 彻底移除 autocast，强制使用绝对安全的 FP32 精度计算前向传播
        loss, loss_topo, loss_speed, _ = model(
            road_seq=road_seq, delta_t=delta_t, delta_d=delta_d, 
            inst_speed=inst_speed, cum_t=cum_t, cum_d=cum_d, 
            hour_seq=hour_seq, road_pad_mask=road_pad_mask
        )
            
        # 🌟 移除 GradScaler，直接反向传播
        loss.backward()
        
        # 保留梯度裁剪，防止物理特征异常值引发的真实梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # 直接更新权重
        optimizer.step()
        
        total_loss += loss.item()
        total_topo_loss += loss_topo.item()
        total_speed_loss += loss_speed.item()
        
        if global_rank == 0:
            pbar.set_postfix({'Loss': f"{loss.item():.4f}", 'Topo': f"{loss_topo.item():.4f}"})
            
    num_batches = len(dataloader)
    return total_loss / num_batches, total_topo_loss / num_batches, total_speed_loss / num_batches

@torch.no_grad()
def validate_epoch(model, dataloader, local_rank, global_rank, world_size, epoch):
    model.eval()
    total_loss, total_topo_loss, total_speed_loss = 0.0, 0.0, 0.0
    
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
        
        # 🌟 移除 autocast
        loss, loss_topo, loss_speed, _ = model(
            road_seq=road_seq, delta_t=delta_t, delta_d=delta_d, 
            inst_speed=inst_speed, cum_t=cum_t, cum_d=cum_d, 
            hour_seq=hour_seq, road_pad_mask=road_pad_mask
        )
            
        total_loss += loss.item()
        total_topo_loss += loss_topo.item()
        total_speed_loss += loss_speed.item()
        
    num_batches = len(dataloader)
    
    # 验证 Loss 汇总平均
    loss_tensor = torch.tensor([total_loss / num_batches, total_topo_loss / num_batches, total_speed_loss / num_batches], device=local_rank)
    reduced_loss = reduce_tensor(loss_tensor, world_size)
    
    return reduced_loss[0].item(), reduced_loss[1].item(), reduced_loss[2].item()

def main():
    # ================= 1. DDP 初始化 =================
    local_rank, global_rank, world_size = setup_ddp()
    
    # --- 核心配置 ---
    BATCH_SIZE_PER_GPU = 64 
    EPOCHS = 30
    LR = 1e-4 * (world_size / 2) 
    WEIGHT_DECAY = 1e-4
    NUM_WORKERS = 4 
    
    ROAD_FEAT_PATH = "data/processed/qformer_road_features.pt"
    TRAIN_INDEX = 'data/green/train_index.npy'
    EVAL_INDEX = 'data/green/eval_index.npy'
    TRAJ_DATA_PATH = "data/processed/qformer_trajectories.pt"
    SAVE_DIR = "./checkpoints"
    
    if global_rank == 0:
        os.makedirs(SAVE_DIR, exist_ok=True)
        print(f"🚀 DDP Initialized (Pure FP32 Mode). World Size: {world_size}")

    # ================= 2. 数据加载 =================
    if global_rank == 0:
        print(">>> 正在初始化 Dataset...")
        
    train_dataset = CrossModalTrajectoryDataset(TRAJ_DATA_PATH, index_npy_path=TRAIN_INDEX)
    valid_dataset = CrossModalTrajectoryDataset(TRAJ_DATA_PATH, index_npy_path=EVAL_INDEX)
    
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=global_rank, shuffle=True)
    valid_sampler = DistributedSampler(valid_dataset, num_replicas=world_size, rank=global_rank, shuffle=False)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE_PER_GPU, 
        sampler=train_sampler, collate_fn=collate_fn_cross_modal, 
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    
    valid_loader = DataLoader(
        valid_dataset, batch_size=BATCH_SIZE_PER_GPU, 
        sampler=valid_sampler, collate_fn=collate_fn_cross_modal, 
        num_workers=NUM_WORKERS, pin_memory=True
    )

    # ================= 3. 模型初始化与 DDP 包裹 =================
    pretrained_features = torch.load(ROAD_FEAT_PATH, map_location='cpu', weights_only=True)
    
    model = TrajectoryQFormerAutoencoder(pretrained_features=pretrained_features, num_queries=12, hidden_dim=256)
    model = model.to(local_rank)
    
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    
    # ================= 4. 优化器 =================
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    best_val_loss = float('inf')
    
    # ================= 5. 训练主循环 =================
    for epoch in range(1, EPOCHS + 1):
        train_sampler.set_epoch(epoch)
        
        train_loss, train_topo, train_speed = train_epoch(model, train_loader, optimizer, local_rank, global_rank, epoch)
        val_loss, val_topo, val_speed = validate_epoch(model, valid_loader, local_rank, global_rank, world_size, epoch)
        
        scheduler.step()
        
        if global_rank == 0:
            print(f"Epoch {epoch:02d}/{EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} (Topo:{train_topo:.4f}, Spd:{train_speed:.4f}) | "
                  f"Val Loss: {val_loss:.4f} (Topo:{val_topo:.4f}, Spd:{val_speed:.4f}) | "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_path = os.path.join(SAVE_DIR, "qformer_best_ddp.pth")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': best_val_loss,
                }, save_path)
                print(f"   🌟 New best model saved to {save_path} (Val Loss: {best_val_loss:.4f})")
                
    cleanup_ddp()

if __name__ == "__main__":
    main()