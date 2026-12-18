#!/usr/bin/env python3
"""App web local (1 arquivo, stdlib) para o pipeline MiniCPM-OCR -> MiniCPM5-2B Compras PT-BR.

Conecta em um servidor local llama-server (OpenAI-compatível) rodando o GGUF
MiniCPM5-2B-PTBR-Compras-Q4_K_M.gguf e opcionalmente MiniCPM-OCR-1.0.
Nunca envia pedidos externos: apenas compara ofertas com cálculo determinístico
em centavos e gera rascunho de Ordem de Compra para revisão humana.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from avaliar import parse_minicpm_output
from gerar_dataset import SYSTEM_PROMPT, TOOLS, calc_oferta, fmt_brl

HTML = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MiniCPM5-2B Compras PT-BR</title>
<style>
body{font-family:system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;background:#0f172a;color:#e2e8f0}
h1{font-size:1.35rem;margin-bottom:.25rem} p.sub{color:#94a3b8;margin-top:0}
textarea,input,button{font:inherit;border-radius:8px;border:1px solid #334155}
textarea{width:100%;min-height:130px;padding:.75rem;background:#1e293b;color:#f8fafc;box-sizing:border-box}
.row{display:flex;gap:.75rem;align-items:center;margin:.75rem 0;flex-wrap:wrap}
button{padding:.6rem 1.1rem;background:#2563eb;color:#fff;border:none;cursor:pointer;font-weight:600}
button:hover{background:#1d4ed8}
pre{background:#020617;padding:1rem;border-radius:8px;overflow:auto;white-space:pre-wrap;border:1px solid #1e293b}
.badge{display:inline-block;padding:.2rem .55rem;border-radius:999px;background:#1e293b;color:#38bdf8;font-size:.8rem}
</style></head><body>
<h1>MiniCPM5-2B Compras PT-BR <span class="badge">100% Offline</span></h1>
<p class="sub">Pipeline OpenBMB: OCR de orçamento → comparação em centavos → rascunho de Ordem de Compra (nunca envia sem aprovação).</p>
<div class="row">
  <label>Foto de orçamento (opcional, usa MiniCPM-OCR se configurado): <input type="file" id="img" accept="image/*"></label>
</div>
<textarea id="msg" placeholder="Ex.: Compare as ofertas para 60 un de Bucha de nylon 8 mm:
- Atacarejo Horizonte: embalagem com 100 un por R$ 24,00 (frete R$ 0,00)
- Central Metais: embalagem com 25 un por R$ 8,00 (frete R$ 0,00)"></textarea>
<div class="row">
  <button onclick="enviar()">Analisar / Cotar</button>
  <span id="st" style="color:#94a3b8"></span>
</div>
<pre id="out">Pronto para testar.</pre>
<script>
async function enviar(){
  const st=document.getElementById('st'), out=document.getElementById('out');
  st.textContent='Processando...'; out.textContent='';
  let img_b64=null;
  const f=document.getElementById('img').files[0];
  if(f){
    img_b64=await new Promise(r=>{const fr=new FileReader();fr.onload=()=>r(fr.result);fr.readAsDataURL(f);});
  }
  const r=await fetch('/api/cotar',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({texto:document.getElementById('msg').value,imagem:img_b64})});
  const d=await r.json();
  st.textContent=r.ok?'Concluído':'Erro';
  out.textContent=d.resposta||JSON.stringify(d,null,2);
}
</script></body></html>"""


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def executar_tool_local(name: str, args: dict) -> dict:
    if name == "calcular_desembolso":
        qtd = int(args["quantidade_necessaria"])
        ofertas = json.loads(args["ofertas_json"]) if isinstance(args["ofertas_json"], str) else args["ofertas_json"]
        return {
            "resultados": [
                {
                    "fornecedor": o["fornecedor"],
                    **calc_oferta(qtd, int(o["qtd_emb"]), int(o["preco_centavos"]), int(o.get("frete_centavos", 0))),
                }
                for o in ofertas
            ]
        }
    if name == "gerar_rascunho_oc":
        return {
            "status": "rascunho_criado",
            "enviado": False,
            "aviso": "Rascunho local aguardando aprovação humana.",
            **args,
            "total_formatado": fmt_brl(int(args["total_centavos"])),
        }
    return {"status": "consulta_local_nao_conectada", "nota": "Cole as ofertas diretamente no texto.", "args": args}


def rodar_pipeline(texto: str, imagem_data_url: str | None, llm_url: str, ocr_url: str | None) -> dict:
    extra_ocr = ""
    if imagem_data_url and ocr_url:
        ocr_resp = _post_json(
            f"{ocr_url.rstrip('/')}/chat/completions",
            {
                "model": "minicpm-ocr",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": imagem_data_url}},
                            {"type": "text", "text": "Transcreva fielmente todos os itens, quantidades, embalagens e preços desta imagem."},
                        ],
                    }
                ],
                "temperature": 0,
                "max_tokens": 1024,
            },
        )
        extra_ocr = ocr_resp["choices"][0]["message"].get("content", "")
        texto = f"{texto}\n\nTexto extraído pelo MiniCPM-OCR:\n{extra_ocr}".strip()

    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": texto},
    ]
    traco = []
    for _ in range(3):
        resp = _post_json(
            f"{llm_url.rstrip('/')}/chat/completions",
            {"model": "minicpm5-2b-compras", "messages": msgs, "tools": TOOLS, "temperature": 0, "max_tokens": 512},
        )
        m = resp["choices"][0]["message"]
        content = m.get("content") or ""
        tcs = m.get("tool_calls") or []
        if not tcs:
            clean, parsed_calls = parse_minicpm_output(content)
            if not parsed_calls:
                return {"resposta": clean, "ocr": extra_ocr, "ferramentas": traco}
            tcs = [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in parsed_calls]

        tc = tcs[0]["function"]
        targs = json.loads(tc["arguments"]) if isinstance(tc["arguments"], str) else tc["arguments"]
        resultado = executar_tool_local(tc["name"], targs)
        traco.append({"tool": tc["name"], "args": targs, "resultado": resultado})
        msgs.append({"role": "assistant", "content": content, "tool_calls": [tcs[0]]})
        msgs.append({"role": "tool", "name": tc["name"], "content": json.dumps(resultado, ensure_ascii=False)})

    return {"resposta": "Limite de passos atingido.", "ocr": extra_ocr, "ferramentas": traco}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18550)
    ap.add_argument("--llm-url", default="http://127.0.0.1:18551/v1")
    ap.add_argument("--ocr-url", default=None)
    args = ap.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/api/cotar":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                res = rodar_pipeline(req.get("texto", ""), req.get("imagem"), args.llm_url, args.ocr_url)
                code = 200
            except Exception as e:
                res = {"erro": str(e)}
                code = 500
            body = json.dumps(res, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *a):
            pass

    print(f"UI MiniCPM5-2B Compras em http://127.0.0.1:{args.port} (LLM={args.llm_url})")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
