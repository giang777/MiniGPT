"""
Bước 5: Trò chuyện với mô hình.

    python chat.py           # chat trong terminal
    python chat.py --test    # chạy bộ câu hỏi thử, kể cả phép tính chưa từng thấy khi huấn luyện
"""
import json
import sys
from pathlib import Path

import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer

ROOT = Path(__file__).parent


class ChatBot:
    def __init__(self, device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = BPETokenizer.load(ROOT / "data" / "tokenizer.json")
        ck = torch.load(ROOT / "ckpt.pt", map_location=self.device)
        self.model = GPT(GPTConfig(**ck["cfg"])).to(self.device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.end = self.tok.special("<|end|>")

    def stream(self, history, temperature=0.5, top_k=40):
        """history: list[(user, assistant)] với lượt cuối có assistant=None. Trả về từng mẩu chữ."""
        prompt = ""
        for u, a in history:
            prompt += f"<|user|>{u}\n<|assistant|>"
            if a is not None:
                prompt += f"{a}<|end|>\n"
        ids = self.tok.encode(prompt)[-(self.model.cfg.block_size - 100):]  # giữ ngữ cảnh vừa cửa sổ
        ctx = torch.tensor([ids], device=self.device)
        for t in self.model.generate(ctx, 150, temperature, top_k, stop_id=self.end):
            yield self.tok.decode([t])

    def reply(self, history, **kw):
        return "".join(self.stream(history, **kw))


def run_tests(bot):
    qs = ["Xin chào", "Bạn là ai?", "Thủ đô của Nhật Bản là gì?", "Transformer là gì?",
          "Trái nghĩa của nóng là gì?", "Bầu trời có màu gì?", "Giá vàng hôm nay thế nào?"]
    for q in qs:
        print(f"Bạn: {q}\nMiniGPT: {bot.reply([(q, None)], temperature=0.3)}\n")
    held = json.loads((ROOT / "data" / "held_out_math.json").read_text())
    ok = 0
    for a, b in held:
        ans = bot.reply([(f"{a} + {b} bằng mấy?", None)], temperature=0.01)
        ok += str(a + b) in ans.replace(f"{a} + {b}", "")
    print(f"Phép cộng CHƯA TỪNG THẤY khi huấn luyện: đúng {ok}/{len(held)}")


def main():
    bot = ChatBot()
    if "--test" in sys.argv:
        return run_tests(bot)
    print("MiniGPT — gõ câu hỏi (Ctrl+C để thoát, /reset để xóa hội thoại)\n")
    history = []
    while True:
        try:
            q = input("Bạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "/reset":
            history = []
            continue
        history.append((q, None))
        print("MiniGPT: ", end="", flush=True)
        ans = ""
        for piece in bot.stream(history):
            ans += piece
            print(piece, end="", flush=True)
        print("\n")
        history[-1] = (q, ans)


if __name__ == "__main__":
    main()
