"""
Giao diện web kiểu ChatGPT: chữ hiện dần theo từng token (streaming).

    python server.py   ->  mở http://localhost:8000
"""

from flask import Flask, Response, request

from chat import ChatBot

app = Flask(__name__)
bot = ChatBot()

PAGE = """<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><title>MiniGPT</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f7f7f8;--fg:#1f2328;--muted:#6b7280;--user:#e8eefc;--line:#e5e7eb}
@media (prefers-color-scheme:dark){:root{--bg:#17181b;--fg:#e6e6e6;--muted:#9aa0a6;--user:#26324d;--line:#2c2e33}}
*{box-sizing:border-box}body{margin:0;font:16px/1.55 system-ui,sans-serif;background:var(--bg);color:var(--fg);display:flex;flex-direction:column;height:100vh}
header{padding:12px 20px;border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:center}
header b{font-size:17px}header span{color:var(--muted);font-size:13px;flex:1}
button{font:inherit;border:1px solid var(--line);background:transparent;color:var(--fg);border-radius:8px;padding:6px 12px;cursor:pointer}
#log{flex:1;overflow-y:auto;padding:24px 0}
.msg{max-width:760px;margin:0 auto 14px;padding:0 20px;display:flex}
.msg div{padding:10px 14px;border-radius:14px;white-space:pre-wrap;max-width:85%}
.user{justify-content:flex-end}.user div{background:var(--user)}
.empty{text-align:center;color:var(--muted);margin-top:20vh}
.chips{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:16px}
form{max-width:760px;width:100%;margin:0 auto;padding:12px 20px 20px;display:flex;gap:8px}
input{flex:1;font:inherit;padding:12px 14px;border-radius:12px;border:1px solid var(--line);background:transparent;color:var(--fg)}
</style></head><body>
<header><b>MiniGPT</b><span>Mô hình Transformer tự huấn luyện trên máy của bạn</span><button id="reset">Cuộc trò chuyện mới</button></header>
<div id="log"></div>
<form id="f"><input id="q" placeholder="Hỏi MiniGPT..." autocomplete="off" autofocus><button>Gửi</button></form>
<script>
const log=document.getElementById('log'),f=document.getElementById('f'),q=document.getElementById('q');
let history=[];
const samples=['Bạn là ai?','Transformer là gì?','Thủ đô của Pháp là gì?','12 + 7 bằng mấy?','Trái nghĩa của cao là gì?'];
function empty(){log.innerHTML='<div class="empty">Bắt đầu trò chuyện<div class="chips"></div></div>';
 const c=log.querySelector('.chips');samples.forEach(s=>{const b=document.createElement('button');b.type='button';b.textContent=s;b.onclick=()=>send(s);c.appendChild(b)});}
function add(cls,text){if(log.querySelector('.empty'))log.innerHTML='';const m=document.createElement('div');m.className='msg '+cls;
 const d=document.createElement('div');d.textContent=text;m.appendChild(d);log.appendChild(m);log.scrollTop=log.scrollHeight;return d;}
async function send(text){add('user',text);history.push([text,null]);const d=add('bot','…');let out='';
 const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({history})});
 const rd=r.body.getReader(),dec=new TextDecoder();
 while(true){const {done,value}=await rd.read();if(done)break;out+=dec.decode(value,{stream:true});d.textContent=out;log.scrollTop=log.scrollHeight;}
 history[history.length-1][1]=out;}
f.onsubmit=e=>{e.preventDefault();const t=q.value.trim();if(t){q.value='';send(t);}};
document.getElementById('reset').onclick=()=>{history=[];empty();};
empty();
</script></body></html>"""


@app.get("/")
def index():
    return PAGE


@app.post("/chat")
def chat():
    history = [tuple(h) for h in request.get_json()["history"]][-4:]   # nhớ 4 lượt gần nhất
    return Response(bot.stream(history), mimetype="text/plain; charset=utf-8")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, threaded=False)
