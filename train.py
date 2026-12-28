"""
Bước 4: Huấn luyện.

Mục tiêu duy nhất của GPT: đoán token tiếp theo. Với mỗi đoạn văn bản x,
nhãn y chính là x dịch sang phải 1 vị trí. Mô hình đoán sai → loss cao →
lan truyền ngược → cập nhật trọng số. Lặp lại vài nghìn lần.

Chạy:  python train.py            (mặc định ~10–15 phút trên Mac M-series)
       python train.py --iters 500 --small   (thử nhanh)
"""
import argparse
import math
import time
from pathlib import Path

import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer

ROOT = Path(__file__).parent
p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=3000)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--vocab", type=int, default=2000)
p.add_argument("--small", action="store_true", help="mô hình nhỏ hơn để thử nhanh")
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(1337)
print(f"Thiết bị: {device}")

# ----------------------------------------------------------- 1. tokenizer
text = (ROOT / "data" / "chat.txt").read_text(encoding="utf-8")
tok_path = ROOT / "data" / "tokenizer.json"
if tok_path.exists():
    tok = BPETokenizer.load(tok_path)
    print(f"Đã tải tokenizer ({len(tok.vocab)} token)")
else:
    print("Huấn luyện tokenizer BPE...")
    tok = BPETokenizer()
    tok.train(text, vocab_size=args.vocab)
    tok.save(tok_path)

ids = torch.tensor(tok.encode(text), dtype=torch.long)
print(f"Dữ liệu: {len(text):,} ký tự -> {len(ids):,} token (nén {len(text) / len(ids):.1f}x)")

# Đánh dấu token nào thuộc câu trả lời của trợ lý: chỉ học cách TRẢ LỜI,
# không cần học cách đặt câu hỏi (giống bước fine-tune hội thoại của ChatGPT).
A, E = tok.special("<|assistant|>"), tok.special("<|end|>")
is_asst = torch.zeros_like(ids, dtype=torch.bool)
inside = False
for i, t in enumerate(ids.tolist()):
    if inside:
        is_asst[i] = True
        if t == E:
            inside = False
    elif t == A:
        inside = True

n = int(0.95 * len(ids))
splits = {"train": (ids[:n], is_asst[:n]), "val": (ids[n:], is_asst[n:])}

# ----------------------------------------------------------- 2. mô hình
cfg = GPTConfig(vocab_size=len(tok.vocab))
if args.small:
    cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.block_size = 4, 4, 192, 128
model = GPT(cfg).to(device)
print(f"Mô hình: {model.num_params() / 1e6:.2f} triệu tham số "
      f"({cfg.n_layer} lớp, {cfg.n_head} đầu, {cfg.n_embd} chiều, ngữ cảnh {cfg.block_size})")


def get_batch(split):
    data, msk = splits[split]
    ix = torch.randint(len(data) - cfg.block_size - 1, (args.batch,))
    x = torch.stack([data[i:i + cfg.block_size] for i in ix])
    y = torch.stack([data[i + 1:i + cfg.block_size + 1] for i in ix])
    m = torch.stack([msk[i + 1:i + cfg.block_size + 1] for i in ix])
    return x.to(device), y.to(device), m.to(device)


@torch.no_grad()
def evaluate(steps=20):
    model.eval()
    out = {}
    for s in splits:
        losses = []
        for _ in range(steps):
            x, y, m = get_batch(s)
            losses.append(model(x, y, m)[1].item())
        out[s] = sum(losses) / len(losses)
    model.train()
    return out


# ----------------------------------------------------------- 3. vòng lặp huấn luyện
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
warmup = 100


def lr_at(it):  # warmup tuyến tính rồi giảm theo cosine
    if it < warmup:
        return args.lr * (it + 1) / warmup
    r = (it - warmup) / max(1, args.iters - warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * r)))


def sample(prompt):
    ctx = torch.tensor([tok.encode(f"<|user|>{prompt}\n<|assistant|>")], device=device)
    out = tok.decode(list(model.generate(ctx, 80, temperature=0.5, stop_id=E)))
    model.train()
    return out


ckpt_path = ROOT / "ckpt.pt"
best = float("inf")
t0 = time.time()
model.train()
for it in range(args.iters + 1):
    if it % 250 == 0 or it == args.iters:
        l = evaluate()
        print(f"[{it:5d}] loss train {l['train']:.3f} | val {l['val']:.3f} | {time.time() - t0:.0f}s")
        print(f"        Thử: 'Thủ đô của Pháp là gì?' -> {sample('Thủ đô của Pháp là gì?')!r}")
        if l["val"] < best:
            best = l["val"]
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, ckpt_path)
    if it == args.iters:
        break
    for g in opt.param_groups:
        g["lr"] = lr_at(it)
    x, y, m = get_batch("train")
    _, loss = model(x, y, m)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

print(f"Xong! val loss tốt nhất {best:.3f}. Đã lưu {ckpt_path}")
