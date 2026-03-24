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
from model1 import TrajectoryQFormerAutoencoder

# ==========================================
# 模块一：分布式环境与核心 Mask 逻辑
# ==========================================
def setup_ddp():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return local_rank, global_rank, world_size

def apply_continuous_masking(road_seq, mask_ratio=0.15):
    bz, seq_len = road_seq.shape
    masked_road_seq = road_seq.clone()
    target_roads = torch.zeros_like(road_seq)
    speed_mask = torch.zeros_like(road_seq, dtype=torch.bool)
    
    for i in range(bz):
        valid_indices = (road_seq[i] != 0).nonzero(as_tuple=True)[0]
        if len(valid_indices) == 0: continue
            
        valid_len = len(valid_indices)
        num_mask = max(1, int(valid_len * mask_ratio)) 
        max_start = max(0, valid_len - num_mask)
        start_idx = torch.randint(0, max_start + 1, (1,)).item()
        mask_indices = valid_indices[start_idx : start_idx + num_mask]
        
        target_roads[i, mask_indices] = road_seq[i, mask_indices]
        masked_road_seq[i, mask_indices] = 0  
        speed_mask[i, mask_indices] = True
        
    return masked_road_seq, target_roads, speed_mask

# ==========================================
# 模块二：精细化追踪的训练与验证循环
# ==========================================
def train_pretrain_epoch(model, dataloader, optimizer, local_rank, global_rank, epoch):
    model.train()
    # 🌟 独立追踪所有 Loss
    total_loss, total_topo, total_speed, total_eta = 0.0, 0.0, 0.0, 0.0
    
    criterion_topo = nn.CrossEntropyLoss(ignore_index=0) 
    criterion_speed = nn.MSELoss()
    criterion_eta = nn.SmoothL1Loss() 
    
    LAMBDA_TOPO, LAMBDA_SPEED, LAMBDA_ETA = 1.0, 0.5, 1.0    
    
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
        optimizer.zero_grad()
        
        masked_road_seq, target_roads, speed_mask = apply_continuous_masking(road_seq)
        
        logits_topo, pred_speed, pred_blind_time = model(
            road_seq=road_seq, delta_t=delta_t, delta_d=delta_d, inst_speed=inst_speed, 
            cum_t=cum_t, cum_d=cum_d, hour_seq=hour_seq, road_pad_mask=road_pad_mask,
            masked_road_seq=masked_road_seq  
        )
        
        loss_topo = criterion_topo(logits_topo.view(-1, logits_topo.size(-1)), target_roads.view(-1))
        
        if speed_mask.sum() > 0:
            loss_speed = criterion_speed(pred_speed[speed_mask], inst_speed[speed_mask])
        else:
            loss_speed = torch.tensor(0.0, device=local_rank, requires_grad=True)
            
        loss_eta = criterion_eta(pred_blind_time, actual_time)
        
        loss = LAMBDA_TOPO * loss_topo + LAMBDA_SPEED * loss_speed + LAMBDA_ETA * loss_eta
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # 累加各项 Loss
        total_loss += loss.item()
        total_topo += loss_topo.item()
        total_speed += loss_speed.item()
        total_eta += loss_eta.item()
        
        if global_rank == 0:
            pbar.set_postfix({
                'Tot': f"{loss.item():.2f}", 
                'Top': f"{loss_topo.item():.2f}",
                'Spd': f"{loss_speed.item():.2f}",
                'ETA': f"{loss_eta.item():.2f}"
            })
            
    num_batches = len(dataloader)
    return total_loss / num_batches, total_topo / num_batches, total_speed / num_batches, total_eta / num_batches

@torch.no_grad()
def valid_pretrain_epoch(model, dataloader, local_rank, global_rank, epoch):
    model.eval()
    total_loss, total_topo, total_speed, total_eta = 0.0, 0.0, 0.0, 0.0
    total_samples = 0
    
    criterion_topo = nn.CrossEntropyLoss(ignore_index=0) 
    criterion_speed = nn.MSELoss()
    criterion_eta = nn.SmoothL1Loss() 
    
    LAMBDA_TOPO, LAMBDA_SPEED, LAMBDA_ETA = 1.0, 0.5, 1.0 
    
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
        bz = road_seq.size(0)
        
        masked_road_seq, target_roads, speed_mask = apply_continuous_masking(road_seq)
        
        logits_topo, pred_speed, pred_blind_time = model(
            road_seq=road_seq, delta_t=delta_t, delta_d=delta_d, inst_speed=inst_speed, 
            cum_t=cum_t, cum_d=cum_d, hour_seq=hour_seq, road_pad_mask=road_pad_mask,
            masked_road_seq=masked_road_seq  
        )
        
        loss_topo = criterion_topo(logits_topo.view(-1, logits_topo.size(-1)), target_roads.view(-1))
        
        if speed_mask.sum() > 0:
            loss_speed = criterion_speed(pred_speed[speed_mask], inst_speed[speed_mask])
        else:
            loss_speed = torch.tensor(0.0, device=local_rank)
            
        loss_eta = criterion_eta(pred_blind_time, actual_time)
        loss = LAMBDA_TOPO * loss_topo + LAMBDA_SPEED * loss_speed + LAMBDA_ETA * loss_eta
        
        # 按照 batch size 进行加权累加，用于后续的高精度跨卡聚合
        total_loss += loss.item() * bz
        total_topo += loss_topo.item() * bz
        total_speed += loss_speed.item() * bz
        total_eta += loss_eta.item() * bz
        total_samples += bz
        
    # 🌟 分布式多卡同步：精确汇聚四个 Loss
    metrics = torch.tensor([total_loss, total_topo, total_speed, total_eta, total_samples], dtype=torch.float64, device=local_rank)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    
    global_samples = metrics[4].item()
    return (
        metrics[0].item() / global_samples, 
        metrics[1].item() / global_samples, 
        metrics[2].item() / global_samples, 
        metrics[3].item() / global_samples
    )

# ==========================================
# 模块三：主程序流
# ==========================================
def main():
    local_rank, global_rank, world_size = setup_ddp()
    
    BATCH_SIZE_PER_GPU = 128
    EPOCHS = 20  # 🌟 精确设置为 20 轮
    LR = 3e-4 * (world_size / 2) 
    
    ROAD_FEAT_PATH = "data/processed/qformer_road_features.pt"
    TRAJ_DATA_PATH = "data/processed/qformer_trajectories.pt"
    TRAIN_INDEX = "data/green/train_index.npy" 
    EVAL_INDEX = "data/green/eval_index.npy"
    
    if global_rank == 0:
        print(f"🚀 Traj-RoPE 双轨制预训练 | 连续掩码激活 | Tokens: 16 | Dim: 256")
        print(f"🛡️ 开启验证集最优保存策略 | 预定轮数: {EPOCHS} Epochs")
    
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
    model = TrajectoryQFormerAutoencoder(pretrained_features, num_queries=16, hidden_dim=256).to(local_rank)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_loss = float('inf')
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        train_sampler.set_epoch(epoch)
        
        # 接收细分的 Loss 返回值
        t_tot, t_top, t_spd, t_eta = train_pretrain_epoch(model, train_loader, optimizer, local_rank, global_rank, epoch)
        v_tot, v_top, v_spd, v_eta = valid_pretrain_epoch(model, valid_loader, local_rank, global_rank, epoch)
        
        scheduler.step()
        
        if global_rank == 0:
            # 🌟 极高可读性的 Debug 日志打印
            print(f"\n[Epoch {epoch:02d}/{EPOCHS}]")
            print(f"  ├─ Train ─ Total: {t_tot:.3f} | Topo: {t_top:.3f} | Spd: {t_spd:.3f} | ETA: {t_eta:.3f}")
            print(f"  └─ Valid ─ Total: {v_tot:.3f} | Topo: {v_top:.3f} | Spd: {v_spd:.3f} | ETA: {v_eta:.3f}")
            
            if v_tot < best_val_loss:
                best_val_loss = v_tot
                print(f"     🔥 刷新最佳预训练基座！(Val Loss 下降至: {best_val_loss:.4f})")
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_loss': best_val_loss
                }, f"checkpoints/best_qformer_pretrain.pth")
                
    if global_rank == 0:
        print(f"\n🎯 20轮双轨制预训练彻底完成。最佳验证 Loss 为 {best_val_loss:.4f}")
        
    dist.destroy_process_group()

if __name__ == "__main__":
    main()