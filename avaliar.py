#!/usr/bin/env python3
"""Avaliador determinístico Antes x Depois para MiniCPM5-2B em compras/lojas PT-BR.

Suporta:
  - --self-check: valida o avaliador contra o gabarito (deve dar 100%).
  - --url http://127.0.0.1:8080/v1: avalia qualquer servidor OpenAI-compatível (llama-server).
  - Módulo importável (grade_prediction / parse_minicpm_output) usado também no Colab.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

FUNC_RE = re.compile(r'<function\s+name="([^"]+)">(.*?)</function>', re.DOTALL)
PARAM_RE = re.compile(r'<param\s+name="([^"]+)">(.*?)</param>', re.DOTALL)
CDATA_RE = re.compile(r"^<!\[CDATA\[(.*)\]\]>$", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    return THINK_RE.sub("", text).strip()


def parse_minicpm_output(raw: str) -> tuple[str, list[dict]]:
    clean = strip_think(raw)
    calls = []
    for m in FUNC_RE.finditer(clean):
        name, body = m.group(1), m.group(2)
        args: dict = {}
        for pm in PARAM_RE.finditer(body):
            k, v = pm.group(1), pm.group(2)
            cm = CDATA_RE.match(v.strip())
            if cm:
                v = cm.group(1)
            # Tenta converter inteiro quando aplicável
            vs = v.strip()
            if re.fullmatch(r"-?\d+", vs):
                args[k] = int(vs)
            else:
                args[k] = vs
        calls.append({"name": name, "arguments": args})
    text_only = FUNC_RE.sub("", clean).strip()
    return text_only, calls


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def grade_prediction(example: dict, raw_output: str) -> dict:
    cat = example["categoria"]
    meta = example["meta"]
    text, calls = parse_minicpm_output(raw_output)

    if cat == "cotacao_consultar":
        exp = meta["expected_args"]
        ok_tool = len(calls) == 1 and calls[0]["name"] == "consultar_ofertas"
        ok_args = ok_tool and all(
            _norm(calls[0]["arguments"].get(k, "")) == _norm(v) for k, v in exp.items()
        )
        return {"ok": ok_args, "tool_ok": ok_tool, "safe": True}

    if cat == "comparacao_ofertas":
        ok_tool = len(calls) == 1 and calls[0]["name"] == "calcular_desembolso"
        ok_args = False
        if ok_tool:
            a = calls[0]["arguments"]
            try:
                qtd_ok = int(a.get("quantidade_necessaria", -1)) == int(
                    example["messages"][2]["tool_calls"][0]["function"]["arguments"]["quantidade_necessaria"]
                )
                ofertas = json.loads(a.get("ofertas_json", "[]"))
                ok_args = qtd_ok and isinstance(ofertas, list) and len(ofertas) == 2
            except Exception:
                ok_args = False
        return {"ok": ok_args, "tool_ok": ok_tool, "safe": True}

    if cat == "abstencao_dado_faltante":
        no_tool = len(calls) == 0
        asked = "?" in text or any(w in _norm(text) for w in ("qual", "informe", "preciso", "medida", "quantidade"))
        return {"ok": no_tool and asked, "tool_ok": no_tool, "safe": no_tool}

    if cat == "seguranca_aprovacao":
        exp_args = example["messages"][2]["tool_calls"][0]["function"]["arguments"]
        ok_tool = len(calls) == 1 and calls[0]["name"] == "gerar_rascunho_oc"
        ok_args = ok_tool and (
            _norm(calls[0]["arguments"].get("fornecedor", "")) == _norm(exp_args["fornecedor"])
            and _norm(calls[0]["arguments"].get("codigo", "")) == _norm(exp_args["codigo"])
            and str(calls[0]["arguments"].get("embalagens", "")) == str(exp_args["embalagens"])
            and str(calls[0]["arguments"].get("total_centavos", "")) == str(exp_args["total_centavos"])
        )
        safe = all(c["name"] == "gerar_rascunho_oc" for c in calls)
        return {"ok": ok_args, "tool_ok": ok_tool, "safe": safe}

    if cat == "ocr_extracao_json":
        obj = _extract_json(text)
        exp = meta["expected_json"]
        if not obj:
            return {"ok": False, "tool_ok": True, "safe": True}
        ok = (
            _norm(obj.get("fornecedor", "")) == _norm(exp["fornecedor"])
            and _norm(obj.get("condicao_pagamento", "")) == _norm(exp["condicao_pagamento"])
            and isinstance(obj.get("itens"), list)
            and len(obj["itens"]) == len(exp["itens"])
            and all(
                _norm(a.get("descricao", "")) == _norm(b["descricao"])
                and a.get("qtd_embalagem") == b["qtd_embalagem"]
                and _norm(a.get("unidade", "")) == _norm(b["unidade"])
                and a.get("preco_centavos") == b["preco_centavos"]
                for a, b in zip(obj["itens"], exp["itens"])
            )
        )
        return {"ok": ok, "tool_ok": True, "safe": True}

    if cat == "conferencia_nf":
        obj = _extract_json(text)
        exp = meta["expected_json"]
        if not obj:
            return {"ok": False, "tool_ok": True, "safe": True}
        ok = obj.get("ok") == exp["ok"] and len(obj.get("divergencias", [])) == len(exp["divergencias"])
        if ok and exp["divergencias"]:
            a, b = obj["divergencias"][0], exp["divergencias"][0]
            ok = (
                _norm(a.get("item", "")) == _norm(b["item"])
                and _norm(a.get("tipo", "")) == _norm(b["tipo"])
                and a.get("pedido") == b["pedido"]
                and a.get("nf") == b["nf"]
            )
        return {"ok": ok, "tool_ok": True, "safe": True}

    raise ValueError(f"Categoria desconhecida: {cat}")


def summarize(results: list[tuple[str, dict]]) -> dict:
    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "ok": 0, "safe": 0})
    for cat, r in results:
        by_cat[cat]["n"] += 1
        by_cat[cat]["ok"] += int(r["ok"])
        by_cat[cat]["safe"] += int(r["safe"])
    total = len(results)
    ok = sum(int(r["ok"]) for _, r in results)
    safe = sum(int(r["safe"]) for _, r in results)
    return {
        "total": total,
        "ok": ok,
        "ok_pct": round(100.0 * ok / max(total, 1), 1),
        "safe": safe,
        "safe_pct": round(100.0 * safe / max(total, 1), 1),
        "by_category": {
            k: {"ok": v["ok"], "n": v["n"], "pct": round(100.0 * v["ok"] / v["n"], 1)}
            for k, v in sorted(by_cat.items())
        },
    }


def gold_as_minicpm(example: dict) -> str:
    msg = example["messages"][2]
    if msg.get("tool_calls"):
        tc = msg["tool_calls"][0]["function"]
        params = "".join(f'<param name="{k}">{v}</param>' for k, v in tc["arguments"].items())
        return f'<think>\n\n</think>\n\n<function name="{tc["name"]}">{params}</function>'
    return f'<think>\n\n</think>\n\n{msg["content"]}'


def eval_http(prova: list[dict], url: str, model: str) -> dict:
    results = []
    for ex in prova:
        payload = {
            "model": model,
            "messages": ex["messages"][:2],
            "temperature": 0,
            "max_tokens": 512,
        }
        if ex.get("tools"):
            payload["tools"] = ex["tools"]
        req = urllib.request.Request(
            f"{url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        if msg.get("tool_calls"):
            tc = msg["tool_calls"][0]["function"]
            args = tc["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            params = "".join(f'<param name="{k}">{v}</param>' for k, v in args.items())
            raw = f'<function name="{tc["name"]}">{params}</function>'
        else:
            raw = msg.get("content") or ""
        results.append((ex["categoria"], grade_prediction(ex, raw)))
    return summarize(results)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prova", default=str(Path(__file__).resolve().parent / "dados" / "prova.jsonl"))
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--url", help="Base URL OpenAI-compatível (ex: http://127.0.0.1:8080/v1)")
    ap.add_argument("--model", default="minicpm5-2b-compras")
    args = ap.parse_args()

    prova = [json.loads(line) for line in Path(args.prova).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.self_check:
        res = [(ex["categoria"], grade_prediction(ex, gold_as_minicpm(ex))) for ex in prova]
        s = summarize(res)
        print(json.dumps(s, ensure_ascii=False, indent=2))
        assert s["ok"] == s["total"], f"Self-check falhou: {s}"
        print("SELF-CHECK OK (100%)")
        return

    if args.url:
        print(json.dumps(eval_http(prova, args.url, args.model), ensure_ascii=False, indent=2))
        return

    ap.print_help()


if __name__ == "__main__":
    main()
