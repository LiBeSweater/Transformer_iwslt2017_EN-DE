import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_from_disk
from utils import pad_sequence


class IWSLTDataset(Dataset):
    def __init__(self, data_dir, split='train', max_len=128, tokenizer=None):
        # 提取具体分好的数据集
        ds = load_from_disk(data_dir)
        if split in ds: self.ds = ds[split]
        else: self.ds = ds
        self.max_len, self.tokenizer = max_len, tokenizer

    def __len__(self): return len(self.ds)

    def __getitem__(self, idx):
        row = self.ds[idx]
        src = row['translation']['en']
        trg = row['translation']['de']
        # 需要给<bos> 和 <eos>留出空位
        src_ids = self.tokenizer.encode(src)[:self.max_len-2]
        trg_ids = self.tokenizer.encode(trg)[:self.max_len-2]
        return {'src': src_ids, 'trg': trg_ids}


def collate_fn(batch, pad_idx=0):
    """批次处理"""
    srcs, trgs = [b['src'] for b in batch], [b['trg'] for b in batch]
    # 整合成为一个tensor 并且padding
    src_pad = torch.tensor(pad_sequence(srcs, pad_idx), dtype=torch.long)
    trg_pad = torch.tensor(pad_sequence(trgs, pad_idx), dtype=torch.long)
    return {'src': src_pad, 'trg': trg_pad}


def get_dataloader(data_dir, tokenizer, split='train', batch_size=32, max_len=128, shuffle=True):
    """ 生成dataloader """
    ds = IWSLTDataset(data_dir, split, max_len, tokenizer)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=4, persistent_workers=True, 
    collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id))