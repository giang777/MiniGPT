# MiniGPT: tự xây một mô hình AI kiểu ChatGPT từ đầu

Dự án này tự viết mọi thứ từ đầu bằng Python và PyTorch. Không dùng model có sẵn.
Kiến trúc giống GPT (nền tảng của ChatGPT) nhưng nhỏ hơn rất nhiều: khoảng **11 triệu tham số**.
GPT-4 hay Gemini có cỡ hàng trăm tỷ tham số.

| Bước | File | Tương ứng với ChatGPT |
|---|---|---|
| 1. Dữ liệu | `data_gen.py` | Văn bản Internet + hội thoại mẫu do người viết |
| 2. Tokenizer BPE | `tokenizer.py` | tiktoken (BPE) |
| 3. Mô hình Transformer | `model.py` | GPT: decoder-only Transformer |
| 4. Huấn luyện | `train.py` | Pre-train và SFT trên hàng nghìn GPU |
| 5. Chat | `chat.py`, `server.py` | Giao diện ChatGPT, streaming từng token |

## Chạy

```bash
python3 -m venv .venv && .venv/bin/pip install torch flask numpy
.venv/bin/python data_gen.py     # tạo ~40.000 đoạn hội thoại tiếng Việt
.venv/bin/python train.py        # huấn luyện ~15 phút trên Mac M-series (GPU MPS)
.venv/bin/python chat.py         # chat trong terminal
.venv/bin/python chat.py --test  # bộ câu hỏi thử + phép cộng chưa từng thấy
.venv/bin/python server.py       # giao diện web tại http://localhost:8000
```

## Cách hoạt động

1. **Tokenizer** tách câu thành token, ví dụ `Thủ đô của Pháp` → `[Thủ][ đô][ của][ Pháp]`, rồi đổi mỗi token thành một số.
2. **Embedding** biến mỗi số thành một vector 384 chiều, cộng thêm vector vị trí.
3. **6 khối Transformer.** Trong mỗi khối, *attention* cho token nhìn các token phía trước để hiểu ngữ cảnh, rồi *MLP* xử lý riêng từng token.
4. **Đầu ra** là xác suất cho từng token trong từ vựng: token nào có khả năng đứng tiếp theo.
5. **Sinh câu trả lời**: chọn một token, nối vào câu rồi lặp lại cho đến khi gặp `<|end|>`. ChatGPT cũng "gõ" từng chữ theo cách này.

Khi huấn luyện, loss chỉ được tính trên phần trả lời của trợ lý (masking). Mô hình học cách *trả lời*, không học cách đặt câu hỏi. Đây là cùng ý tưởng với bước SFT (Supervised Fine-Tuning) của ChatGPT.

## Giới hạn và cách nâng cấp

Mô hình chỉ biết những gì có trong `data_gen.py`, gồm chào hỏi, khái niệm AI/khoa học, thủ đô, từ trái nghĩa và cộng trừ đến 20. Với câu hỏi ngoài phạm vi đó, nó sẽ trả lời sai hoặc vô nghĩa. Muốn mô hình "khôn" hơn thì cần nhiều dữ liệu và nhiều tính toán hơn:

- **Pre-train trên văn bản thật**: Wikipedia tiếng Việt, báo chí, sách (hàng GB). Tăng `vocab` lên khoảng 32k và tăng `n_layer`/`n_embd`.
- **Scale**: mô hình 100M+ tham số cần GPU NVIDIA và huấn luyện nhiều ngày.
- **SFT** trên hội thoại do người viết, sau đó **RLHF/DPO** để câu trả lời hữu ích và an toàn hơn.
- **Cách thực tế nhất** để có chất lượng gần ChatGPT: fine-tune một model mở có sẵn (Qwen, Llama) bằng LoRA trên dữ liệu riêng.
