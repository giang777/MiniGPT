"""
Bước 1: Tạo dữ liệu huấn luyện.

ChatGPT được huấn luyện trên hàng nghìn tỷ từ lấy từ Internet, rồi được tinh chỉnh
(fine-tune) trên hàng trăm nghìn đoạn hội thoại mẫu do con người viết.
Ở đây ta mô phỏng giai đoạn thứ hai ở quy mô nhỏ: sinh tự động vài chục nghìn đoạn
hội thoại tiếng Việt theo định dạng chat:

    <|user|>câu hỏi
    <|assistant|>câu trả lời<|end|>

Mô hình sẽ học: thấy <|assistant|> thì viết câu trả lời, viết xong thì sinh <|end|>.
"""
import json
import random
import unicodedata
from pathlib import Path

random.seed(42)
OUT = Path(__file__).parent / "data"
NAME = "MiniGPT"

# ---------------------------------------------------------------- kiến thức nền
CAPITALS = {
    "Việt Nam": "Hà Nội", "Nhật Bản": "Tokyo", "Hàn Quốc": "Seoul",
    "Trung Quốc": "Bắc Kinh", "Pháp": "Paris", "Anh": "London", "Đức": "Berlin",
    "Ý": "Rome", "Tây Ban Nha": "Madrid", "Thái Lan": "Bangkok", "Lào": "Viêng Chăn",
    "Campuchia": "Phnôm Pênh", "Mỹ": "Washington D.C.", "Nga": "Moskva",
    "Úc": "Canberra", "Canada": "Ottawa", "Ấn Độ": "New Delhi",
    "Indonesia": "Jakarta", "Malaysia": "Kuala Lumpur", "Philippines": "Manila",
    "Ai Cập": "Cairo", "Brazil": "Brasília", "Argentina": "Buenos Aires",
    "Bồ Đào Nha": "Lisbon", "Hà Lan": "Amsterdam", "Thụy Điển": "Stockholm",
    "Na Uy": "Oslo", "Phần Lan": "Helsinki", "Ba Lan": "Warszawa", "Hy Lạp": "Athens",
}

CONCEPTS = {
    "trí tuệ nhân tạo": "Trí tuệ nhân tạo (AI) là lĩnh vực nghiên cứu giúp máy tính thực hiện những việc cần trí thông minh như hiểu ngôn ngữ, nhận diện hình ảnh và ra quyết định.",
    "học máy": "Học máy (machine learning) là một nhánh của AI, trong đó máy tính tự học quy luật từ dữ liệu thay vì được lập trình từng bước.",
    "học sâu": "Học sâu (deep learning) là phương pháp học máy dùng mạng nơ-ron nhiều tầng để học các đặc trưng phức tạp từ dữ liệu.",
    "mạng nơ-ron": "Mạng nơ-ron là mô hình toán học gồm nhiều lớp nút được nối với nhau bằng các trọng số. Khi huấn luyện, các trọng số được điều chỉnh để giảm sai số.",
    "Transformer": "Transformer là kiến trúc mạng nơ-ron ra đời năm 2017. Điểm cốt lõi của nó là cơ chế attention, giúp mỗi từ nhìn vào các từ khác trong câu để hiểu ngữ cảnh. GPT, Gemini và Claude đều dựa trên Transformer.",
    "attention": "Attention là cơ chế cho phép mô hình tính xem mỗi từ nên chú ý đến những từ nào khác. Mỗi từ tạo ra truy vấn (query), khóa (key) và giá trị (value), rồi lấy tổng có trọng số của các giá trị.",
    "mô hình ngôn ngữ lớn": "Mô hình ngôn ngữ lớn (LLM) là mạng Transformer có hàng tỷ tham số, được huấn luyện để đoán từ tiếp theo trên lượng văn bản khổng lồ. ChatGPT và Gemini là các ví dụ.",
    "token": "Token là đơn vị nhỏ mà mô hình ngôn ngữ xử lý. Một token có thể là một từ, một phần của từ hoặc một dấu câu. Văn bản được tách thành token trước khi đưa vào mô hình.",
    "tokenizer": "Tokenizer là bộ tách văn bản thành các token và chuyển chúng thành số. Thuật toán phổ biến là BPE, ghép dần các cặp ký tự hay đi cùng nhau thành token mới.",
    "embedding": "Embedding là cách biểu diễn mỗi token bằng một vector số. Các từ có nghĩa gần nhau sẽ có vector gần nhau.",
    "huấn luyện mô hình": "Huấn luyện mô hình là quá trình cho mô hình xem dữ liệu, đo sai số bằng hàm mất mát rồi dùng lan truyền ngược để cập nhật trọng số, lặp lại nhiều lần.",
    "hàm mất mát": "Hàm mất mát (loss) đo mức độ sai của mô hình. Với mô hình ngôn ngữ, ta dùng cross-entropy để đo mô hình đoán từ tiếp theo kém đến đâu. Loss càng thấp càng tốt.",
    "lan truyền ngược": "Lan truyền ngược (backpropagation) là thuật toán tính đạo hàm của hàm mất mát theo từng trọng số, để biết nên điều chỉnh trọng số theo hướng nào.",
    "fine-tune": "Fine-tune là tinh chỉnh một mô hình đã được huấn luyện sẵn trên một tập dữ liệu nhỏ hơn để nó làm tốt một nhiệm vụ cụ thể, ví dụ trò chuyện.",
    "RLHF": "RLHF là học tăng cường từ phản hồi của con người. Con người chấm điểm các câu trả lời, rồi mô hình được tối ưu để đưa ra câu trả lời được chấm cao hơn.",
    "GPU": "GPU là bộ xử lý đồ họa, có hàng nghìn lõi tính toán song song nên rất phù hợp để huấn luyện mạng nơ-ron.",
    "Python": "Python là ngôn ngữ lập trình dễ học, cú pháp gọn gàng, được dùng rất nhiều trong AI, khoa học dữ liệu và phát triển web.",
    "PyTorch": "PyTorch là thư viện mã nguồn mở để xây dựng và huấn luyện mạng nơ-ron bằng Python. MiniGPT được viết bằng PyTorch.",
    "lập trình": "Lập trình là viết các chỉ dẫn bằng ngôn ngữ mà máy tính hiểu được để máy tính thực hiện công việc mong muốn.",
    "thuật toán": "Thuật toán là một dãy các bước rõ ràng để giải quyết một bài toán, ví dụ thuật toán sắp xếp hay thuật toán tìm kiếm.",
    "Internet": "Internet là mạng máy tính toàn cầu, kết nối hàng tỷ thiết bị để trao đổi thông tin.",
    "dữ liệu": "Dữ liệu là các thông tin được thu thập như văn bản, số liệu, hình ảnh. Mô hình AI học từ dữ liệu, nên dữ liệu càng tốt thì mô hình càng tốt.",
    "ChatGPT": "ChatGPT là trợ lý trò chuyện do OpenAI phát triển, dựa trên các mô hình GPT. Nó được huấn luyện trước trên lượng văn bản lớn rồi tinh chỉnh bằng hội thoại mẫu và RLHF.",
    "Gemini": "Gemini là họ mô hình AI do Google phát triển, có thể xử lý văn bản, hình ảnh và âm thanh.",
    "quang hợp": "Quang hợp là quá trình cây xanh dùng ánh sáng mặt trời, nước và khí cacbonic để tạo ra chất hữu cơ và giải phóng khí oxy.",
    "Trái Đất": "Trái Đất là hành tinh thứ ba tính từ Mặt Trời và là nơi duy nhất được biết có sự sống. Trái Đất quay quanh Mặt Trời mất khoảng 365 ngày.",
    "Mặt Trời": "Mặt Trời là ngôi sao ở trung tâm Hệ Mặt Trời. Nó cung cấp ánh sáng và nhiệt cho Trái Đất.",
    "nước": "Nước là chất lỏng không màu, gồm hai nguyên tử hydro và một nguyên tử oxy. Ở áp suất thường, nước sôi ở 100 độ C và đóng băng ở 0 độ C.",
}

ANTONYMS = [
    ("nóng", "lạnh"), ("cao", "thấp"), ("to", "nhỏ"), ("nhanh", "chậm"),
    ("vui", "buồn"), ("sáng", "tối"), ("mới", "cũ"), ("dài", "ngắn"),
    ("giàu", "nghèo"), ("mạnh", "yếu"), ("đúng", "sai"), ("xa", "gần"),
    ("đẹp", "xấu"), ("khó", "dễ"), ("nặng", "nhẹ"), ("trên", "dưới"),
    ("trước", "sau"), ("mở", "đóng"), ("thắng", "thua"), ("sống", "chết"),
]

COLORS = {
    "lá cây": "xanh lá", "bầu trời": "xanh dương", "máu": "đỏ", "tuyết": "trắng",
    "than": "đen", "chuối chín": "vàng", "quả cam": "cam", "mây": "trắng",
}

# --------------------------------------------------------------- các mẫu câu
def pick(xs):
    return random.choice(xs)


def greet():
    u = pick(["Xin chào", "Chào bạn", "chào", "Hello", "Hi", "Chào MiniGPT",
              "Xin chào bạn!", "Alo", "Chào buổi sáng", "Hey"])
    a = pick([
        f"Xin chào! Mình là {NAME}. Mình có thể giúp gì cho bạn?",
        "Chào bạn! Bạn muốn hỏi gì hôm nay?",
        "Chào bạn, rất vui được trò chuyện với bạn. Mình giúp gì được không?",
    ])
    return u, a


def identity():
    qa = [
        (["Bạn là ai?", "Bạn là gì?", "Giới thiệu về bạn đi", "Bạn tên gì?",
          "Tên bạn là gì?", "bạn là ai vậy"],
         [f"Mình là {NAME}, một mô hình ngôn ngữ nhỏ được xây dựng từ đầu bằng PyTorch. Mình hoạt động giống ChatGPT nhưng nhỏ hơn hàng nghìn lần.",
          f"Mình là {NAME}, một trợ lý AI nhỏ. Mình được huấn luyện để đoán từ tiếp theo, giống như ChatGPT và Gemini."]),
        (["Ai tạo ra bạn?", "Ai đã huấn luyện bạn?", "Bạn được tạo ra như thế nào?"],
         [f"Mình được tạo ra bằng cách tự viết một mô hình Transformer bằng PyTorch rồi huấn luyện trên máy tính cá nhân với dữ liệu hội thoại tiếng Việt.",
          "Mình được huấn luyện từ đầu trên một máy Mac, với mã nguồn Transformer tự viết và dữ liệu hội thoại tiếng Việt tự tạo."]),
        (["Bạn có bao nhiêu tham số?", "Bạn lớn cỡ nào?", "Bạn có thông minh như ChatGPT không?"],
         ["Mình chỉ có vài triệu tham số, trong khi các mô hình lớn như ChatGPT có hàng trăm tỷ tham số. Vì vậy mình biết ít hơn nhiều.",
          "Mình rất nhỏ, chỉ vài triệu tham số. ChatGPT và Gemini lớn hơn mình hàng chục nghìn lần nên thông minh hơn nhiều."]),
        (["Bạn hoạt động như thế nào?", "Bạn trả lời bằng cách nào?", "Làm sao bạn hiểu câu hỏi?"],
         ["Mình đọc câu hỏi dưới dạng các token, rồi đoán lần lượt từng token tiếp theo có khả năng cao nhất. Ghép các token lại sẽ thành câu trả lời.",
          "Mình là mô hình Transformer. Mình chuyển câu hỏi thành các token, dùng attention để hiểu ngữ cảnh, rồi sinh câu trả lời từng token một."]),
        (["Bạn biết làm gì?", "Bạn giúp được gì?", "Bạn có thể làm gì?"],
         ["Mình có thể chào hỏi, giải thích một số khái niệm về AI và khoa học, cho biết thủ đô các nước, tìm từ trái nghĩa và làm phép cộng trừ đơn giản."]),
    ]
    qs, ans = pick(qa)
    return pick(qs), pick(ans)


def thanks():
    u = pick(["Cảm ơn bạn", "Cảm ơn nhé", "cảm ơn", "Thanks", "Tuyệt vời, cảm ơn!", "Hay quá"])
    a = pick(["Không có gì! Bạn cần gì cứ hỏi mình nhé.", "Rất vui vì giúp được bạn!",
              "Không có chi. Chúc bạn một ngày tốt lành!"])
    return u, a


def bye():
    u = pick(["Tạm biệt", "Bye", "Hẹn gặp lại", "Mình đi đây", "Chào nhé, tạm biệt"])
    a = pick(["Tạm biệt bạn! Hẹn gặp lại.", "Chào bạn, chúc bạn một ngày vui vẻ!",
              "Tạm biệt! Khi nào cần cứ quay lại hỏi mình nhé."])
    return u, a


def capital():
    c, cap = random.choice(list(CAPITALS.items()))
    u = pick([f"Thủ đô của {c} là gì?", f"Thủ đô {c} là thành phố nào?",
              f"{c} có thủ đô là gì?", f"Cho mình biết thủ đô của {c}",
              f"thủ đô của {c}?"])
    a = pick([f"Thủ đô của {c} là {cap}.", f"{cap} là thủ đô của {c}.",
              f"Thủ đô của {c} là {cap} nhé."])
    return u, a


def concept():
    k, v = random.choice(list(CONCEPTS.items()))
    u = pick([f"{k} là gì?", f"{k[0].upper() + k[1:]} là gì?", f"Giải thích {k} cho mình",
              f"Bạn biết gì về {k}?", f"Cho mình hỏi {k} là gì?", f"Hãy giải thích về {k}"])
    return u, v


def antonym():
    a, b = random.choice(ANTONYMS)
    if random.random() < 0.5:
        a, b = b, a
    u = pick([f"Từ trái nghĩa với \"{a}\" là gì?", f"Trái nghĩa của {a} là gì?",
              f"Tìm từ trái nghĩa với từ {a}"])
    r = pick([f"Từ trái nghĩa với \"{a}\" là \"{b}\".", f"Trái nghĩa của {a} là {b}."])
    return u, r


def color():
    k, v = random.choice(list(COLORS.items()))
    u = pick([f"{k[0].upper() + k[1:]} có màu gì?", f"Màu của {k} là gì?"])
    return u, pick([f"{k[0].upper() + k[1:]} thường có màu {v}.", f"Màu của {k} là màu {v}."])


# Phép cộng trừ: giữ lại một số phép tính KHÔNG đưa vào dữ liệu huấn luyện
# để kiểm tra xem mô hình có "hiểu" hay chỉ học thuộc.
HELD_OUT = {(a, b) for a in range(21) for b in range(21) if (a * 7 + b * 3) % 17 == 0}


def math():
    while True:
        a, b = random.randint(0, 20), random.randint(0, 20)
        if (a, b) not in HELD_OUT:
            break
    if random.random() < 0.5:
        op, r = "+", a + b
        u = pick([f"{a} + {b} bằng mấy?", f"{a} cộng {b} bằng bao nhiêu?",
                  f"Tính {a} + {b}", f"{a}+{b}=?"])
    else:
        if a < b:
            a, b = b, a
        op, r = "-", a - b
        u = pick([f"{a} - {b} bằng mấy?", f"{a} trừ {b} bằng bao nhiêu?",
                  f"Tính {a} - {b}", f"{a}-{b}=?"])
    return u, pick([f"{a} {op} {b} = {r}.", f"Kết quả là {r}.", f"{a} {op} {b} bằng {r}."])


def unknown():
    topic = pick(["giá vàng hôm nay", "thời tiết ngày mai", "tỷ số trận bóng tối qua",
                  "tin tức mới nhất", "giá Bitcoin", "lịch chiếu phim tuần này"])
    u = pick([f"Cho mình biết {topic}", f"{topic[0].upper() + topic[1:]} thế nào?",
              f"Bạn có biết {topic} không?"])
    a = pick(["Xin lỗi, mình không truy cập được Internet nên không biết thông tin mới. Bạn hãy tra cứu trên một trang tin đáng tin cậy nhé.",
              "Mình không có thông tin thời gian thực vì mình chỉ là một mô hình nhỏ chạy offline. Bạn thử tìm trên mạng nhé."])
    return u, a


GENERATORS = [(greet, 3), (identity, 4), (thanks, 2), (bye, 1), (capital, 6),
              (concept, 8), (antonym, 4), (color, 2), (math, 8), (unknown, 2)]


def dialogue():
    """Một đoạn hội thoại 1–3 lượt. Thỉnh thoảng mở đầu bằng chào hỏi."""
    fns = [g for g, _ in GENERATORS]
    ws = [w for _, w in GENERATORS]
    turns = []
    if random.random() < 0.3:
        turns.append(greet())
    for _ in range(random.choice([1, 1, 2, 3])):
        turns.append(random.choices(fns, ws)[0]())
    if random.random() < 0.2:
        turns.append(thanks())
    text = ""
    for u, a in turns:
        text += f"<|user|>{u}\n<|assistant|>{a}<|end|>\n"
    return unicodedata.normalize("NFC", text)


def main(n=40000):
    OUT.mkdir(exist_ok=True)
    dialogs = [dialogue() for _ in range(n)]
    (OUT / "chat.txt").write_text("".join(dialogs), encoding="utf-8")
    (OUT / "held_out_math.json").write_text(json.dumps(sorted(HELD_OUT)))
    size = sum(len(d) for d in dialogs)
    print(f"Đã tạo {n} đoạn hội thoại, {size / 1e6:.1f} triệu ký tự -> {OUT / 'chat.txt'}")
    print("Ví dụ:\n" + dialogs[0] + dialogs[1])


if __name__ == "__main__":
    main()
