import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
import os

# 🌟 适配 1：从最新的 model1 导入基座
from dataset.dataset import CrossModalTrajectoryDataset, collate_fn_cross_modal
from model1 import TrajectoryQFormerAutoencoder

# ==========================================
# 模块一：分布式环境与包装类
# ==========================================
def setup_ddp():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return local_rank, global_rank, world_size

class TrajectoryClassifier(nn.Module):
    def __init__(self, qformer_base, num_classes, freeze_base=False):
        super().__init__()
        self.qformer_base = qformer_base
        self.hidden_dim = qformer_base.hidden_dim
        
        if freeze_base:
            for param in self.qformer_base.parameters():
                param.requires_grad = False
            print("❄️ [Linear Probing]: 基座已冻结，仅训练单层分类头。")
        else:
            for param in self.qformer_base.parameters():
                param.requires_grad = True
            print("🔥 [Full Fine-tuning]: 基座已解冻，端到端全参微调。")
            
        # 分类头：可加入 Dropout 防止过拟合
        self.cls_head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim, num_classes)
        )
        
    def forward(self, road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask):
        # 🌟 纯粹特征提取：只调用 encode，绕过预训练时的任务头
        compressed_tokens = self.qformer_base.encode(
            road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask
        )
        global_repr = compressed_tokens.mean(dim=1)
        logits = self.cls_head(global_repr)
        return logits

# ==========================================
# 模块二：训练与验证 (DDP 适配版)
# ==========================================
def train_cls_epoch(model, dataloader, optimizer, criterion, local_rank, global_rank, epoch):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    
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
        labels = batch['labels'].to(local_rank)
        
        optimizer.zero_grad()
        # 显式指定 dtype 为 torch.bfloat16 绕过底层的 FP16 溢出
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits = model(road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask)
            loss = criterion(logits, labels)
            
        loss.backward()
        # 梯度裁剪防止爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        if global_rank == 0:
            pbar.set_postfix({'Loss': f"{loss.item():.4f}", 'Acc': f"{100.*correct/total:.2f}%"})
        
    return total_loss / len(dataloader)

@torch.no_grad()
def valid_cls_epoch(model, dataloader, criterion, local_rank, global_rank, epoch):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    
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
        labels = batch['labels'].to(local_rank)
        
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits = model(road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask)
            loss = criterion(logits, labels)
        
        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
    # 跨卡聚合指标
    metrics = torch.tensor([total_loss, correct, total], dtype=torch.float64, device=local_rank)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    
    global_loss = metrics[0].item() / metrics[2].item()
    global_acc = metrics[1].item() / metrics[2].item()
    
    return global_loss, global_acc

def main():
    local_rank, global_rank, world_size = setup_ddp()
    
    BATCH_SIZE_PER_GPU = 64  # 🌟 适配 2：防爆显存，稳健降至 32
    EPOCHS = 30
    NUM_CLASSES = 3     
    LR = 2e-5 * (world_size / 2) # DDP 学习率线性缩放
    FREEZE_BASE = False 
    
    ROAD_FEAT_PATH = "data/processed/qformer_road_features.pt"
    TRAJ_DATA_PATH = "data/processed/qformer_trajectories.pt"
    TRAIN_INDEX = "data/green/train_index.npy"
    EVAL_INDEX = "data/green/eval_index.npy"
    
    # 🌟 适配 3：指向刚刚通过验证集筛选出来的最佳权重
    PRETRAINED_CKPT = "checkpoints/best_qformer_pretrain.pth" 
    
    if global_rank == 0:
        print(f"🚀 DDP 分类微调启动. World Size: {world_size}")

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
    
    # 🌟 适配 4：基座配置升级！16 Tokens, 256 Dim
    model_base = TrajectoryQFormerAutoencoder(pretrained_features=pretrained_features, num_queries=16, hidden_dim=256)
    
    # 更稳健的权重加载逻辑
    if os.path.exists(PRETRAINED_CKPT):
        state_dict = torch.load(PRETRAINED_CKPT, map_location='cpu')
        # 兼容最新脚本带 'model_state_dict' 包装的情况
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        clean_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model_base.load_state_dict(clean_state_dict, strict=True)
        if global_rank == 0: print("✅ 预训练权重加载成功。")
    else:
        if global_rank == 0: print("⚠️ 未找到预训练权重，将随机初始化！")

    model = TrajectoryClassifier(qformer_base=model_base, num_classes=NUM_CLASSES, freeze_base=FREEZE_BASE).to(local_rank)
    
    # 🌟 极度关键：在分类任务中，由于基座预训练的盲测ETA头、速度头等参数没被用到，必须开启 True！
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        train_sampler.set_epoch(epoch)
        
        train_loss = train_cls_epoch(model, train_loader, optimizer, criterion, local_rank, global_rank, epoch)
        val_loss, val_acc = valid_cls_epoch(model, valid_loader, criterion, local_rank, global_rank, epoch)
        scheduler.step()
        
        if global_rank == 0:
            print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%")
            
            if val_acc > best_acc:
                best_acc = val_acc
                print(f"   🌟 最佳分类模型刷新！(ACC: {best_acc*100:.2f}%)")

    if global_rank == 0:
        print(f"\n🎯 下游分类微调完成。最佳验证准确率 (Best ACC): {best_acc*100:.2f}%")
        
    dist.destroy_process_group()

if __name__ == "__main__":
    main()