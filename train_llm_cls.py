import os
import re
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm
import deepspeed

# 导入底层基建
from dataset.dataset import CrossModalTrajectoryDataset
from model import TrajectoryQFormerAutoencoder

# ==========================================
# 1. Traj-Qwen3 MLLM 模型架构 (256维升维版)
# ==========================================
class TrajectoryQwen3MLLM(nn.Module):
    def __init__(self, qformer_checkpoint, qwen_path="/data/home/leihx/model/qwen3_4b"): 
        super().__init__()
        
        road_features = torch.load("data/processed/qformer_road_features.pt", map_location='cpu', weights_only=False)
        self.qformer = TrajectoryQFormerAutoencoder(road_features, num_queries=12, hidden_dim=256)
        
        if os.path.exists(qformer_checkpoint):
            self.qformer.load_state_dict(torch.load(qformer_checkpoint, map_location='cpu'), strict=False)
        self.qformer = self.qformer.to(torch.bfloat16)
        for param in self.qformer.parameters():
            param.requires_grad = False
            
        self.tokenizer = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True)
        self.tokenizer.add_special_tokens({'additional_special_tokens': ['<traj>']})
        self.traj_token_id = self.tokenizer.convert_tokens_to_ids('<traj>')
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            
        self.llm = AutoModelForCausalLM.from_pretrained(
            qwen_path, torch_dtype=torch.bfloat16, trust_remote_code=True
        )
        self.llm.resize_token_embeddings(len(self.tokenizer))
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=64, lora_alpha=128, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        self.llm = get_peft_model(self.llm, lora_config)
        
        llm_hidden_dim = self.llm.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(256, llm_hidden_dim),
            nn.GELU(),
            nn.Linear(llm_hidden_dim, llm_hidden_dim)
        ).to(torch.bfloat16)

    def forward(self, input_ids, attention_mask, road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask, labels=None):
        """训练前向传播"""
        with torch.no_grad():
            traj_features = self.qformer.encode(
                road_seq, delta_t.to(torch.bfloat16), delta_d.to(torch.bfloat16), 
                inst_speed.to(torch.bfloat16), cum_t.to(torch.bfloat16), 
                cum_d.to(torch.bfloat16), hour_seq, road_pad_mask
            )
        traj_embeddings = self.projector(traj_features)
        
        inputs_embeds = self.llm.get_base_model().model.embed_tokens(input_ids)
        traj_mask = (input_ids == self.traj_token_id)
        inputs_embeds[traj_mask] = traj_embeddings.view(-1, traj_embeddings.shape[-1])
        
        outputs = self.llm(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)
        return outputs.loss

    @torch.no_grad()
    def generate_answer(self, input_ids, attention_mask, road_seq, delta_t, delta_d, inst_speed, cum_t, cum_d, hour_seq, road_pad_mask):
        """在线验证生成"""
        traj_features = self.qformer.encode(
            road_seq, delta_t.to(torch.bfloat16), delta_d.to(torch.bfloat16), 
            inst_speed.to(torch.bfloat16), cum_t.to(torch.bfloat16), 
            cum_d.to(torch.bfloat16), hour_seq, road_pad_mask
        )
        traj_embeddings = self.projector(traj_features)
        
        inputs_embeds = self.llm.get_base_model().model.embed_tokens(input_ids)
        traj_mask = (input_ids == self.traj_token_id)
        inputs_embeds[traj_mask] = traj_embeddings.view(-1, traj_embeddings.shape[-1])
        
        outputs = self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=5,
            temperature=0.0,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id
        )
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

# ==========================================
# 2. 动态 Padding Collate Function
# ==========================================
def collate_fn_qwen3_dynamic(batch, tokenizer, is_eval=False):
    traj_str = "<traj>" * 12
    system_prompt = "<|im_start|>system\n你是一个专业的城市交通分析AI，能够理解复杂的轨迹嵌入特征并推断出行规律。<|im_end|>\n"
    
    raw_prompts, ground_truths = [], []
    input_ids_list, labels_list = [], []
    
    for item in batch:
        user_content = (
            "我将为你提供一段用户在城市路网中移动的轨迹表征。\n"
            f"轨迹数据：{traj_str}\n\n"
            "判断该用户的出行模式（Call Type）。\n"
            "选项：\n0 - 类别 A\n1 - 类别 B\n2 - 类别 C\n\n"
            "请直接输出对应的类别序号，不需要其他解释。/no_think"
        )
        user_prompt = f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
        answer = str(item.get('call_type', 0))
        ground_truths.append(int(answer))
        
        if is_eval:
            raw_prompts.append(system_prompt + user_prompt)
        else:
            full_text = system_prompt + user_prompt + f"{answer}<|im_end|>\n"
            raw_prompts.append(full_text)
            
            context_ids = tokenizer(system_prompt + user_prompt, add_special_tokens=False).input_ids
            full_ids = tokenizer(full_text, add_special_tokens=False).input_ids
            labels = [-100] * len(context_ids) + full_ids[len(context_ids):]
            input_ids_list.append(torch.tensor(full_ids))
            labels_list.append(torch.tensor(labels))

    if is_eval:
        tokenizer.padding_side = 'left' 
        inputs = tokenizer(raw_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        input_ids = inputs.input_ids
        attention_mask = inputs.attention_mask
        labels_tensor = None
    else:
        tokenizer.padding_side = 'right' 
        pad_id = tokenizer.pad_token_id
        input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=pad_id)
        attention_mask = (input_ids != pad_id).long()
        labels_tensor = pad_sequence(labels_list, batch_first=True, padding_value=-100)

    road_seqs = [item['road_seq'] for item in batch]
    delta_ts = [item['delta_t'] for item in batch]
    delta_ds = [item['delta_d'] for item in batch]
    inst_speeds = [item['inst_speed'] for item in batch]
    cum_ts = [item['cum_t'] for item in batch]
    cum_ds = [item['cum_d'] for item in batch]
    hour_seqs = [item['hour_seq'] for item in batch]
    
    road_lens = torch.tensor([len(seq) for seq in road_seqs])
    road_seq_padded = pad_sequence(road_seqs, batch_first=True, padding_value=0)
    delta_t_padded = pad_sequence(delta_ts, batch_first=True, padding_value=0.0)
    delta_d_padded = pad_sequence(delta_ds, batch_first=True, padding_value=0.0)
    inst_speed_padded = pad_sequence(inst_speeds, batch_first=True, padding_value=0.0)
    cum_t_padded = pad_sequence(cum_ts, batch_first=True, padding_value=0.0)
    cum_d_padded = pad_sequence(cum_ds, batch_first=True, padding_value=0.0)
    hour_seq_padded = pad_sequence(hour_seqs, batch_first=True, padding_value=0)
    
    max_road_len = road_seq_padded.size(1)
    road_pad_mask = torch.arange(max_road_len).expand(len(road_lens), max_road_len) >= road_lens.unsqueeze(1)

    return {
        "input_ids": input_ids, "attention_mask": attention_mask, "labels": labels_tensor,
        "road_seq": road_seq_padded, "delta_t": delta_t_padded, "delta_d": delta_d_padded, 
        "inst_speed": inst_speed_padded, "cum_t": cum_t_padded, "cum_d": cum_d_padded,
        "hour_seq": hour_seq_padded, "road_pad_mask": road_pad_mask,
        "raw_prompts": raw_prompts, "ground_truths": ground_truths
    }

# ==========================================
# 3. 联合微调主循环
# ==========================================
def main():
    deepspeed.init_distributed(dist_backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if global_rank == 0:
        print(">>> 🚀 启动 Qwen3 联合微调 (附带在线生成验证)...")

    model = TrajectoryQwen3MLLM(qformer_checkpoint="checkpoints/traj_qformer_best.pth").to(device)
    batch_size = 16
    
    train_dataset = CrossModalTrajectoryDataset("data/processed/qformer_trajectories.pt", index_npy_path="data/green/train_index.npy")
    eval_dataset = CrossModalTrajectoryDataset("data/processed/qformer_trajectories.pt", index_npy_path="data/green/eval_index.npy")
    
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    eval_sampler = DistributedSampler(eval_dataset, shuffle=False)
    
    train_collate = lambda b: collate_fn_qwen3_dynamic(b, model.tokenizer, is_eval=False)
    eval_collate = lambda b: collate_fn_qwen3_dynamic(b, model.tokenizer, is_eval=True)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=train_collate, num_workers=4)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, sampler=eval_sampler, collate_fn=eval_collate, num_workers=4)

    optimizer = optim.AdamW([
        {"params": model.projector.parameters(), "lr": 1e-4, "weight_decay": 1e-4},
        {"params": filter(lambda p: p.requires_grad, model.llm.parameters()), "lr": 2e-5, "weight_decay": 0.0}
    ])

    ds_config = {
        "train_micro_batch_size_per_gpu": batch_size,
        "gradient_accumulation_steps": 1,
        "bf16": {"enabled": True},
        "zero_optimization": {"stage": 2, "allgather_partitions": True, "reduce_scatter": True},
        "gradient_clipping": 1.0,
    }
    model_engine, optimizer, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)

    epochs = 20
    global_step = 0
    best_acc = 0.0

    for epoch in range(epochs):
        train_sampler.set_epoch(epoch)
        model_engine.train()
        total_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]") if global_rank == 0 else train_loader
        
        for batch in pbar:
            raw_prompts = batch.pop("raw_prompts")
            batch.pop("ground_truths")
            
            inputs = {k: v.to(device) for k, v in batch.items()}
            loss = model_engine(**inputs)
            model_engine.backward(loss)
            model_engine.step()
            
            total_loss += loss.item()
            global_step += 1
            
            if global_rank == 0:
                pbar.set_postfix({'Loss': f"{loss.item():.4f}", 'Step': global_step})
                if global_step % 50 == 1:
                    print(f"\n[🔧 Debug Train] Step {global_step} | Loss: {loss.item():.4f}")
                    print(f"输入示例: ...{raw_prompts[0][-100:]}")
                    print("-" * 50)

        # ==========================================
        # 🌟 验证评估环节
        # ==========================================
        model_engine.eval()
        local_correct, local_total = 0, 0
        
        eval_pbar = tqdm(eval_loader, desc=f"Epoch {epoch+1} [Eval Generate]") if global_rank == 0 else eval_loader
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(eval_pbar):
                gts = batch.pop("ground_truths")
                raw_prompts = batch.pop("raw_prompts")
                
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                output_texts = model_engine.module.generate_answer(**inputs)
                
                for i, out_text in enumerate(output_texts):
                    match = re.search(r'\d', out_text)
                    pred_class = int(match.group()) if match else -1
                    if pred_class == gts[i]:
                        local_correct += 1
                    local_total += 1
                    
                    if global_rank == 0:
                        is_normal_print = (batch_idx < 3 and i < 2)
                        is_anomaly = (pred_class not in [0, 1, 2])
                        
                        if is_normal_print or is_anomaly:
                            print(f"\n[🔍 Debug Eval] Batch {batch_idx+1} | Sample {i+1}")
                            clean_eval_prompt = raw_prompts[i].replace("<traj>" * 12, "[12个轨迹特征占位符]")
                            print(f"▼ 模型收到的提问 (截断结尾) ▼\n...{clean_eval_prompt[-150:]}")
                            print(f"▼ 模型的原始生成 (Raw Output) ▼\n{repr(out_text)}")
                            
                            if is_anomaly:
                                print(f"⚠️ 警告: 格式异常或未提取到有效类别！")
                            elif pred_class != gts[i]:
                                print(f"❌ 预测错误: 预测类别 [{pred_class}] | 真实类别 [{gts[i]}]")
                            else:
                                print(f"✅ 预测正确: 预测类别 [{pred_class}] | 真实类别 [{gts[i]}]")
                            print("-" * 60)

        metrics = torch.tensor([local_correct, local_total], device=device)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        
        if global_rank == 0:
            eval_acc = metrics[0].item() / max(metrics[1].item(), 1)
            print(f"\n📈 Epoch {epoch+1} 结束 | 训练均 Loss: {(total_loss/len(train_loader)):.4f} | 🌟 真实生成 ACC: {eval_acc:.4f}\n")
            
            if eval_acc > best_acc:
                best_acc = eval_acc
                save_dir = "checkpoints/traj_qwen3/best"
                os.makedirs(save_dir, exist_ok=True)
                unwrapped_llm = model_engine.module.llm
                unwrapped_llm.save_pretrained(f"{save_dir}/lora_adapter")
                torch.save(model_engine.module.projector.state_dict(), f"{save_dir}/projector.pth")
                print(f"🏆 最佳 ACC 刷新! 模型已保存 (Best ACC: {best_acc:.4f})")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()