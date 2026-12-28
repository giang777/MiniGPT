"""
Bước 2: Tokenizer BPE (Byte Pair Encoding) tự viết.

Mô hình không đọc được chữ, chỉ đọc được số. Tokenizer chuyển văn bản thành dãy số.
BPE (thuật toán GPT dùng) hoạt động như sau:
  1. Bắt đầu với từng ký tự là một token.
  2. Đếm cặp token đứng cạnh nhau xuất hiện nhiều nhất, ví dụ ("n", "g").
  3. Ghép cặp đó thành token mới "ng". Lặp lại đến khi đủ kích thước từ vựng.
Kết quả: các từ hay gặp ("không", " thủ đô") thành 1 token, từ hiếm bị tách nhỏ.
"""
import json
import re
import unicodedata
from collections import Counter

SPECIAL = ["<|user|>", "<|assistant|>", "<|end|>", "<|unk|>"]
# Tách văn bản thành các "mảnh" (chữ kèm khoảng trắng phía trước, số, dấu câu)
# để BPE không ghép xuyên qua ranh giới từ.
PIECE_RE = re.compile(r" ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+", re.UNICODE)
SPECIAL_RE = re.compile("(" + "|".join(re.escape(s) for s in SPECIAL) + ")")


class BPETokenizer:
    def __init__(self):
        self.vocab = list(SPECIAL)      # id -> chuỗi
        self.merges = []                # danh sách cặp (a, b) theo thứ tự học
        self._build_index()

    def _build_index(self):
        self.stoi = {s: i for i, s in enumerate(self.vocab)}
        self.rank = {tuple(m): i for i, m in enumerate(self.merges)}
        self.cache = {}

    # ------------------------------------------------------------- huấn luyện
    def train(self, text, vocab_size=2000, verbose=True):
        text = unicodedata.normalize("NFC", text)
        pieces = Counter()
        for part in SPECIAL_RE.split(text):
            if part and part not in SPECIAL:
                pieces.update(PIECE_RE.findall(part))
        chars = sorted({c for p in pieces for c in p})
        self.vocab = list(SPECIAL) + chars
        self.merges = []
        words = {tuple(p): n for p, n in pieces.items()}

        while len(self.vocab) < vocab_size:
            pairs = Counter()
            for w, n in words.items():
                for a, b in zip(w, w[1:]):
                    pairs[a, b] += n
            if not pairs:
                break
            (a, b), cnt = pairs.most_common(1)[0]
            if cnt < 2:
                break
            new = a + b
            self.merges.append((a, b))
            self.vocab.append(new)
            words = {self._merge(w, a, b, new): n for w, n in words.items()}
            if verbose and len(self.vocab) % 250 == 0:
                print(f"  vocab {len(self.vocab)}: ghép {a!r}+{b!r} -> {new!r} ({cnt} lần)")
        self._build_index()

    @staticmethod
    def _merge(w, a, b, new):
        out, i = [], 0
        while i < len(w):
            if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                out.append(new)
                i += 2
            else:
                out.append(w[i])
                i += 1
        return tuple(out)

    # --------------------------------------------------------- mã hóa / giải mã
    def _encode_piece(self, piece):
        if piece in self.cache:
            return self.cache[piece]
        w = list(piece)
        while len(w) > 1:
            # ghép cặp có thứ hạng (học được sớm nhất) cao nhất
            best = min(((self.rank.get((x, y), 1e9), i) for i, (x, y) in enumerate(zip(w, w[1:]))))
            if best[0] == 1e9:
                break
            i = best[1]
            w[i:i + 2] = [w[i] + w[i + 1]]
        ids = [self.stoi.get(t, self.stoi["<|unk|>"]) for t in w]
        self.cache[piece] = ids
        return ids

    def encode(self, text):
        text = unicodedata.normalize("NFC", text)
        ids = []
        for part in SPECIAL_RE.split(text):
            if not part:
                continue
            if part in self.stoi and part in SPECIAL:
                ids.append(self.stoi[part])
            else:
                for p in PIECE_RE.findall(part):
                    ids.extend(self._encode_piece(p))
        return ids

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def special(self, name):
        return self.stoi[name]

    # ------------------------------------------------------------ lưu / tải
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "merges": self.merges}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        tok = cls()
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        tok.vocab, tok.merges = d["vocab"], [tuple(m) for m in d["merges"]]
        tok._build_index()
        return tok
