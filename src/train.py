import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
import argparse, os, matplotlib.pyplot as plt, json
from model import Transformer
from data import get_dataloader
from utils import set_seed, save_checkpoint, load_checkpoint, count_parameters, noam_lambda
from transformers import AutoTokenizer, MarianTokenizer
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.chrf_score import corpus_chrf
from torch import amp
from torch.optim.lr_scheduler import LambdaLR


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='../data/iwslt2017-en-de')
    p.add_argument('--save_dir', default='../results/run3')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--d_model', type=int, default=256)
    p.add_argument('--n_heads', type=int, default=8)
    p.add_argument('--d_ff', type=int, default=1024)
    p.add_argument('--num_encoder_layers', type=int, default=4)
    p.add_argument('--num_decoder_layers', type=int, default=4)
    p.add_argument('--max_len', type=int, default=128)
    p.add_argument('--disable_posenc', action='store_true')
    p.add_argument('--disable_residual', action='store_true')
    p.add_argument('--disable_layernorm', action='store_true')
    p.add_argument('--disable_FFN', action='store_true')
    p.add_argument('--lr', type=float, default=1.0)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=202511)
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--patience', type=int, default=4)
    p.add_argument('--warmup_steps', type=int, default=4000)
    return p.parse_args()


def shift_right(trg, bos=1):
    """右移一位并在开头添加BOS"""
    out = torch.full_like(trg, bos)
    out[:, 1:] = trg[:, :-1]
    return out


@torch.no_grad()
def evaluate(model, dataloader, tok, device):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=tok.pad_token_id,label_smoothing=0.1)
    total_loss, all_refs, all_hyps = 0, [], []

    for batch in tqdm(dataloader, desc="Evaluating"):
        src, trg = batch['src'].to(device), batch['trg'].to(device)
        trg_in = shift_right(trg, tok.bos_token_id or tok.eos_token_id)

        logits = model(src, trg_in, tok.pad_token_id)
        loss = criterion(logits.view(-1, logits.size(-1)), trg.view(-1))
        total_loss += loss.item()

        preds = logits.argmax(dim=-1)
        for ref, hyp in zip(trg.cpu().tolist(), preds.cpu().tolist()):
            ref_tokens = tok.convert_ids_to_tokens(
                [t for t in ref if t not in [tok.pad_token_id, tok.eos_token_id, tok.bos_token_id]]
            )
            hyp_tokens = tok.convert_ids_to_tokens(
                [t for t in hyp if t not in [tok.pad_token_id, tok.eos_token_id, tok.bos_token_id]]
            )
            all_refs.append([ref_tokens])
            all_hyps.append(hyp_tokens)

    bleu = corpus_bleu(all_refs, all_hyps) * 100
    chrf = corpus_chrf(
        [[" ".join(r[0])] for r in all_refs],
        [" ".join(h) for h in all_hyps]
    ) * 100
    avg_loss = total_loss / len(dataloader)
    return avg_loss, bleu, chrf


import matplotlib.pyplot as plt

def plot_curves(train_losses, val_losses, bleu_scores, chrf_scores, lr_list, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Loss 曲线
    axes[0, 0].plot(train_losses, label='Train Loss', color='tab:blue', marker='o')
    axes[0, 0].plot(val_losses, label='Val Loss', color='tab:orange', marker='o')
    axes[0, 0].set_title('Training & Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle='--', alpha=0.6)

    # BLEU 曲线
    axes[0, 1].plot(bleu_scores, color='tab:green', linestyle='--', marker='x', label='BLEU')
    axes[0, 1].set_title('Validation BLEU')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('BLEU Score')
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle='--', alpha=0.6)

    # ChrF 曲线
    axes[1, 0].plot(chrf_scores, color='tab:red', linestyle='-.', marker='s', label='ChrF')
    axes[1, 0].set_title('Validation ChrF')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('ChrF Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle='--', alpha=0.6)

    # 学习率变化曲线
    axes[1, 1].plot(lr_list, color='tab:purple', label='Learning Rate')
    axes[1, 1].set_title('Learning Rate Schedule (Noam)')
    axes[1, 1].set_xlabel('Step')
    axes[1, 1].set_ylabel('LR')
    axes[1, 1].legend()
    axes[1, 1].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def train():
    args = get_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"[Info] Using device: {device}")

    # 获取模型文件夹的绝对路径（确保该路径下有tokenizer相关文件）
    local_dir = os.path.abspath("../src/opus-mt-en-de")
    print("模型路径:", local_dir)

    tok = MarianTokenizer.from_pretrained(
        local_dir,
        local_files_only=True,
        repo_type=None
    )

    # 数据加载
    train_loader = get_dataloader(args.data_dir, tok, "train", args.batch_size, 128, True)
    val_loader = get_dataloader(args.data_dir, tok, "validation", args.batch_size, 128, False)
    test_loader = get_dataloader(args.data_dir, tok, "test", args.batch_size, 128, False)

    # 模型构建
    model = Transformer(
        src_vocab=tok.vocab_size,
        trg_vocab=tok.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        enc_layers=args.num_encoder_layers,
        dec_layers=args.num_decoder_layers,
        max_len=args.max_len,
        use_posenc=not args.disable_posenc,
        use_residual=not args.disable_residual,
        use_layernorm=not args.disable_layernorm,
        use_FFN= not args.disable_FFN,
    ).to(device)

    para_size = count_parameters(model)
    optimizer = AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=args.weight_decay)
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: noam_lambda(step, args.d_model, args.warmup_steps)
    )

    criterion = nn.CrossEntropyLoss(ignore_index=tok.pad_token_id,label_smoothing=0.1)
    scaler = amp.GradScaler("cuda")    # AMP 的梯度缩放器
    os.makedirs(args.save_dir, exist_ok=True)

    start_epoch, best_bleu, patience_counter = 1, 0, 0
    train_losses, val_losses, bleu_scores, chrf_scores, lr_list = [], [], [], [], []

    if args.resume:
        model, optimizer, start_epoch = load_checkpoint(model, optimizer, args.resume, device)
        print(f"[Info] Resumed from {args.resume} (epoch {start_epoch})")

    # ========== Training Loop ==========
    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {ep}")

        for b in pbar:
            src, trg = b['src'].to(device), b['trg'].to(device)
            bos_id = tok.bos_token_id or tok.eos_token_id
            trg_in = shift_right(trg, bos_id)

            optimizer.zero_grad()

            # AMP自动混合精度
            with amp.autocast("cuda"):
                logits = model(src, trg_in, tok.pad_token_id)
                loss = criterion(logits.view(-1, logits.size(-1)), trg.view(-1))

            # AMP梯度缩放
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            lr_list.append(scheduler.get_last_lr()[0])
            pbar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        val_loss, bleu, chrf = evaluate(model, val_loader, tok, device)
        print(f"[Epoch {ep}] Train Loss={avg_loss:.4f} | Val Loss={val_loss:.4f} | BLEU={bleu:.3f} | CHRF={chrf:.3f}")

        train_losses.append(avg_loss)
        val_losses.append(val_loss)
        bleu_scores.append(bleu)
        chrf_scores.append(chrf)

        # 记录最佳模型
        if bleu > best_bleu:
            best_bleu, patience_counter = bleu, 0
            save_checkpoint(model, optimizer, ep, os.path.join(args.save_dir, "model_best.pt"))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"[Early Stop] BLEU has not improved for {args.patience} epochs.")
                break

    #  绘图与保存结果
    plot_path = os.path.join(args.save_dir, "training_curve.png")
    plot_curves(train_losses, val_losses, bleu_scores, chrf_scores, lr_list, plot_path)
    print(f"[Info] Curves saved to {plot_path}")

    #  测试阶段
    print(f"[Info] Loading best model for test evaluation ...")
    model.load_state_dict(torch.load(os.path.join(args.save_dir, "model_best.pt"))["model"])
    test_loss, test_bleu, test_chrf = evaluate(model, test_loader, tok, device)
    print(f"[Final Test] Loss={test_loss:.4f} | BLEU={test_bleu:.4f} | CHRF={test_chrf:.4f}")

    #  保存最终结果
    result_json = {
        "model_parameters": vars(args),
        "model_parameters_size": para_size,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_bleu_scores": bleu_scores,
        "val_chrf_scores": chrf_scores,
        "val_best_bleu": best_bleu,
        "final_test_loss": test_loss,
        "final_test_bleu": test_bleu,
        "final_test_chrf": test_chrf,
    }
    with open(os.path.join(args.save_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=4)

    print("[Info] Training complete. Results saved.")

if __name__ == '__main__':
    train()