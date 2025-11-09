import torch
import os
import random
import numpy as np

def set_seed(seed: int = 42):
    """
    固定随机种子，保证实验可复现
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[Info] Random seed set to {seed}")


def save_checkpoint(model, optimizer, epoch, save_path):
    """
    保存模型和优化器状态
    """
    state = {
        'epoch': epoch,
        'model': model.state_dict(),
        'optimizer_state': optimizer.state_dict()
    }
    torch.save(state, save_path)
    print(f"[Info]  Saved checkpoint: {save_path}")


def load_checkpoint(model, optimizer, checkpoint_path, device):
    """
    从指定路径加载 checkpoint
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f" Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    epoch = ckpt.get('epoch', 1)

    print(f"[Info]  Loaded checkpoint '{checkpoint_path}' (epoch {epoch})")
    return model, optimizer, epoch + 1  # 返回下一个 epoch


def count_parameters(model):
    """
    打印模型参数数量（用于调试和统计）
    """
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Info] Trainable Parameters: {total:,}")
    return total

def pad_sequence(seqs, pad_idx=0, max_len=None):
    if max_len is None:
        max_len = max(len(s) for s in seqs)
    return [s + [pad_idx]*(max_len-len(s)) for s in seqs]

def noam_lambda(step, model_size, warmup_steps=4000):
    if step == 0:
        step = 1
    return (model_size ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))
