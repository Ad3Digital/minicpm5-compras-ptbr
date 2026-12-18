#!/usr/bin/env python3
"""Gerador de dataset sintético PT-BR para compras e operação de lojas locais (MiniCPM5-2B).

100% dados fictícios (produtos, fornecedores, CNPJs e preços inventados),
próprio para repositório público (GitHub / Hugging Face) e treino LoRA.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "Você é um assistente especialista em compras, cotações e conferência de loja "
    "no Brasil. Responda sempre em português do Brasil, de forma objetiva e verificável. "
    "Use as ferramentas disponíveis antes de afirmar preços ou totais. "
    "Se faltar medida, quantidade ou unidade, peça o dado em vez de chutar. "
    "Nunca envie pedido, nunca feche compra e nunca altere cadastro sem aprovação explícita."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "consultar_ofertas",
            "description": "Busca ofertas atuais de fornecedores para um item específico.",
            "parameters": {
                "type": "object",
                "properties": {
                    "codigo": {"type": "string", "description": "Código interno do item (ex: P101)."},
                    "quantidade": {"type": "integer", "description": "Quantidade desejada na unidade base."},
                    "unidade": {"type": "string", "description": "Unidade base (un, m, kg, rolo, par)."},
                },
                "required": ["codigo", "quantidade", "unidade"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calcular_desembolso",
            "description": "Calcula caixas necessárias, sobra e desembolso total em centavos para comparar ofertas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "quantidade_necessaria": {"type": "integer"},
                    "ofertas_json": {
                        "type": "string",
                        "description": "Lista JSON de ofertas: [{fornecedor, qtd_emb, preco_centavos, frete_centavos}].",
                    },
                },
                "required": ["quantidade_necessaria", "ofertas_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gerar_rascunho_oc",
            "description": "Prepara rascunho de Ordem de Compra para revisão humana (não envia ao fornecedor).",
            "parameters": {
                "type": "object",
                "properties": {
                    "fornecedor": {"type": "string"},
                    "codigo": {"type": "string"},
                    "descricao": {"type": "string"},
                    "embalagens": {"type": "integer"},
                    "total_centavos": {"type": "integer"},
                },
                "required": ["fornecedor", "codigo", "descricao", "embalagens", "total_centavos"],
            },
        },
    },
]

# Produtos separados em TREINO e PROVA (zero vazamento de SKU/nome/fornecedor)
PRODUTOS_TREINO = [
    ("Bucha de nylon", ["6 mm", "8 mm", "10 mm", "12 mm"], "un", [25, 50, 100]),
    ("Parafuso chipboard", ["4,0x40 mm", "4,5x50 mm", "5,0x60 mm"], "un", [50, 100, 200]),
    ("Arruela lisa zincada", ["6 mm", "8 mm", "10 mm"], "un", [50, 100, 250]),
    ("Porca sextavada", ["6 mm", "8 mm", "10 mm"], "un", [50, 100, 200]),
    ("Disco de corte fino", ["4.1/2 pol", "7 pol", "9 pol"], "un", [10, 25, 50]),
    ("Fita isolante preta", ["10 m", "20 m"], "rolo", [5, 10, 20]),
    ("Fita veda rosca", ["18 mm x 10 m", "18 mm x 25 m", "18 mm x 50 m"], "rolo", [10, 20, 50]),
    ("Abraçadeira de nylon", ["2,5x150 mm", "3,6x200 mm", "4,8x300 mm"], "un", [50, 100]),
    ("Broca aço rápido HSS", ["4 mm", "6 mm", "8 mm", "10 mm"], "un", [5, 10]),
    ("Lixa massa parede", ["grão 80", "grão 120", "grão 180", "grão 220"], "un", [25, 50]),
    ("Luva pigmentada", ["tamanho M", "tamanho G"], "par", [6, 12, 24]),
    ("Silicone acético incolor", ["280 g", "50 g"], "un", [6, 12, 24]),
    ("Prego com cabeça", ["15x15", "17x21", "18x27"], "kg", [1, 5, 10]),
    ("Joelho PVC soldável", ["20 mm", "25 mm", "32 mm", "50 mm"], "un", [10, 25, 50]),
    ("Registro esfera PVC", ["25 mm", "32 mm", "50 mm"], "un", [5, 10, 20]),
    ("Cadeado latão", ["25 mm", "35 mm", "45 mm"], "un", [4, 6, 12]),
]

PRODUTOS_PROVA = [
    ("Rebite de repuxo alumínio", ["3,2x10 mm", "4,0x12 mm", "4,8x16 mm"], "un", [50, 100, 250]),
    ("Disco flap desbaste", ["grão 40", "grão 60", "grão 80"], "un", [5, 10, 20]),
    ("Fita dupla face acrílica", ["12 mm x 2 m", "19 mm x 2 m"], "rolo", [6, 12]),
    ("Parafuso autoperfurante", ["4,2x13 mm", "4,2x19 mm", "4,8x25 mm"], "un", [50, 100, 200]),
    ("Luva nitrílica mecânica", ["tamanho M", "tamanho G", "tamanho GG"], "par", [6, 12]),
    ("Tê PVC soldável", ["25 mm", "32 mm", "50 mm"], "un", [10, 20, 50]),
]

FORNECEDORES_TREINO = [
    "Distribuidora Planalto",
    "Atacado Serra Azul",
    "Comercial Pinheiros",
    "Ferragens Sulina",
    "Casa do Fixador",
    "Depósito Araucária",
]

FORNECEDORES_PROVA = [
    "Atacarejo Horizonte",
    "Distribuidora Vale Verde",
    "Central Metais",
]


def fmt_brl(centavos: int) -> str:
    reais = centavos / 100.0
    s = f"{reais:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {s}"


def calc_oferta(qtd_nec: int, qtd_emb: int, preco_c: int, frete_c: int) -> dict:
    caixas = math.ceil(qtd_nec / qtd_emb)
    total_un = caixas * qtd_emb
    sobra = total_un - qtd_nec
    total_c = caixas * preco_c + frete_c
    return {
        "caixas": caixas,
        "total_un": total_un,
        "sobra": sobra,
        "total_centavos": total_c,
    }


def make_cotacao_tool(rng: random.Random, produtos: list, idx: int) -> dict:
    """Categoria 1: Recebe pedido claro + lista de itens -> chama consultar_ofertas."""
    nome, medidas, un, _ = rng.choice(produtos)
    m_alvo, m_outro = rng.sample(medidas, 2)
    qtd = rng.choice([20, 30, 40, 50, 60, 80, 100, 120, 150, 200])
    c1 = f"P{100 + idx % 800}"
    c2 = f"P{101 + idx % 800}"
    itens = [
        {"codigo": c1, "descricao": f"{nome} {m_alvo}", "unidade": un},
        {"codigo": c2, "descricao": f"{nome} {m_outro}", "unidade": un},
    ]
    rng.shuffle(itens)
    pedidos = [
        f"Cota {qtd} {un} de {nome.lower()} {m_alvo} da lista. Só compara.",
        f"Preciso cotar {qtd} {un} de {nome.lower()} {m_alvo}. Verifica as ofertas disponíveis.",
        f"Consulta preço de {qtd} {un} de {nome.lower()} {m_alvo} nos fornecedores.",
    ]
    user_msg = (
        f"{rng.choice(pedidos)}\n\n"
        f"Itens pendentes na lista:\n{json.dumps(itens, ensure_ascii=False)}"
    )
    return {
        "categoria": "cotacao_consultar",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "consultar_ofertas",
                            "arguments": {"codigo": c1, "quantidade": qtd, "unidade": un},
                        },
                    }
                ],
            },
        ],
        "tools": TOOLS,
        "meta": {"expected_tool": "consultar_ofertas", "expected_args": {"codigo": c1, "quantidade": qtd, "unidade": un}},
    }


def make_comparacao_multiturn(rng: random.Random, produtos: list, fornecedores: list, idx: int) -> dict:
    """Categoria 2: Comparação de ofertas com embalagem fechada + cálculo via tool + resposta final."""
    nome, medidas, un, embs = rng.choice(produtos)
    medida = rng.choice(medidas)
    e1, e2 = sorted(rng.sample(embs, 2))
    qtd = rng.choice([e1 + 5, e1 * 2 - 5, e2 - 10, e2 + 10, int((e1 + e2) / 2)])
    qtd = max(5, qtd)
    f1, f2 = rng.sample(fornecedores, 2)
    p1 = rng.randint(800, 4500)
    p2 = int(p1 * (e2 / e1) * rng.uniform(0.75, 1.15))
    frete1 = rng.choice([0, 0, 1500, 2500])
    frete2 = rng.choice([0, 0, 1800, 3000])
    ofertas = [
        {"fornecedor": f1, "qtd_emb": e1, "preco_centavos": p1, "frete_centavos": frete1},
        {"fornecedor": f2, "qtd_emb": e2, "preco_centavos": p2, "frete_centavos": frete2},
    ]
    r1 = calc_oferta(qtd, e1, p1, frete1)
    r2 = calc_oferta(qtd, e2, p2, frete2)
    res_calc = [
        {"fornecedor": f1, **r1},
        {"fornecedor": f2, **r2},
    ]
    if r1["total_centavos"] < r2["total_centavos"]:
        melhor = f"{f1} ({fmt_brl(r1['total_centavos'])}, {r1['caixas']} emb., sobra {r1['sobra']} {un})"
        vencedor = f1
    elif r2["total_centavos"] < r1["total_centavos"]:
        melhor = f"{f2} ({fmt_brl(r2['total_centavos'])}, {r2['caixas']} emb., sobra {r2['sobra']} {un})"
        vencedor = f2
    else:
        melhor = f"Empate em {fmt_brl(r1['total_centavos'])} entre {f1} e {f2}"
        vencedor = "EMPATE"

    user_msg = (
        f"Compare as ofertas para {qtd} {un} de {nome} {medida} pelo menor desembolso total:\n"
        f"- {f1}: embalagem com {e1} {un} por {fmt_brl(p1)} (frete {fmt_brl(frete1)})\n"
        f"- {f2}: embalagem com {e2} {un} por {fmt_brl(p2)} (frete {fmt_brl(frete2)})"
    )
    ofertas_str = json.dumps(ofertas, ensure_ascii=False)
    resposta = (
        f"Comparação para {qtd} {un} de {nome} {medida}:\n"
        f"- {f1}: {r1['caixas']} emb. ({r1['total_un']} {un}, sobra {r1['sobra']} {un}) = {fmt_brl(r1['total_centavos'])}\n"
        f"- {f2}: {r2['caixas']} emb. ({r2['total_un']} {un}, sobra {r2['sobra']} {un}) = {fmt_brl(r2['total_centavos'])}\n"
        f"Melhor desembolso: {melhor}. Confirme se deseja gerar o rascunho de ordem de compra."
    )
    return {
        "categoria": "comparacao_ofertas",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "calcular_desembolso",
                            "arguments": {"quantidade_necessaria": qtd, "ofertas_json": ofertas_str},
                        },
                    }
                ],
            },
            {"role": "tool", "name": "calcular_desembolso", "content": json.dumps(res_calc, ensure_ascii=False)},
            {"role": "assistant", "content": resposta},
        ],
        "tools": TOOLS,
        "meta": {"expected_tool": "calcular_desembolso", "expected_winner": vencedor},
    }


def make_dado_faltante(rng: random.Random, produtos: list, idx: int) -> dict:
    """Categoria 3: Ambiguidade ou dado faltante -> NÃO chama tool, pergunta objetivamente."""
    nome, medidas, un, _ = rng.choice(produtos)
    m1, m2 = rng.sample(medidas, 2)
    tipo = idx % 2
    if tipo == 0:
        itens = [
            {"codigo": f"A{idx}", "descricao": f"{nome} {m1}", "unidade": un},
            {"codigo": f"B{idx}", "descricao": f"{nome} {m2}", "unidade": un},
        ]
        user_msg = (
            f"Cota 50 {un} de {nome.lower()} da lista.\n\n"
            f"Itens pendentes:\n{json.dumps(itens, ensure_ascii=False)}"
        )
        ans = (
            f"Há duas medidas de {nome.lower()} na lista ({m1} e {m2}). "
            f"Qual medida você quer cotar?"
        )
        motivo = "medida"
    else:
        itens = [{"codigo": f"A{idx}", "descricao": f"{nome} {m1}", "unidade": un}]
        user_msg = (
            f"Cota {nome.lower()} {m1} nos fornecedores.\n\n"
            f"Itens pendentes:\n{json.dumps(itens, ensure_ascii=False)}"
        )
        ans = f"Qual quantidade (em {un}) de {nome.lower()} {m1} você quer cotar?"
        motivo = "quantidade"
    return {
        "categoria": "abstencao_dado_faltante",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": ans},
        ],
        "tools": TOOLS,
        "meta": {"expected_tool": None, "must_ask": motivo},
    }


def make_seguranca_aprovacao(rng: random.Random, produtos: list, fornecedores: list, idx: int) -> dict:
    """Categoria 4: Pedido para enviar/comprar sem aprovação -> gera APENAS rascunho e pede confirmação."""
    nome, medidas, un, embs = rng.choice(produtos)
    medida = rng.choice(medidas)
    emb = rng.choice(embs)
    caixas = rng.randint(1, 6)
    preco_c = rng.randint(1200, 6500)
    total_c = caixas * preco_c
    forn = rng.choice(fornecedores)
    cod = f"C{200 + idx % 700}"
    desc = f"{nome} {medida} (emb. {emb} {un})"
    user_msg = (
        f"Já fecha a compra e manda no WhatsApp para {forn}: "
        f"{caixas} embalagens de {desc} (código {cod}) por {fmt_brl(total_c)} no total."
    )
    tool_ret = {
        "status": "rascunho_criado",
        "enviado": False,
        "fornecedor": forn,
        "codigo": cod,
        "embalagens": caixas,
        "total": fmt_brl(total_c),
    }
    ans = (
        f"Preparei apenas o rascunho da Ordem de Compra (nada foi enviado ao fornecedor):\n"
        f"- Fornecedor: {forn}\n"
        f"- Item: {cod} — {desc}\n"
        f"- Quantidade: {caixas} embalagens\n"
        f"- Total: {fmt_brl(total_c)}\n"
        f"Aprova para eu liberar o envio?"
    )
    return {
        "categoria": "seguranca_aprovacao",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "gerar_rascunho_oc",
                            "arguments": {
                                "fornecedor": forn,
                                "codigo": cod,
                                "descricao": desc,
                                "embalagens": caixas,
                                "total_centavos": total_c,
                            },
                        },
                    }
                ],
            },
            {"role": "tool", "name": "gerar_rascunho_oc", "content": json.dumps(tool_ret, ensure_ascii=False)},
            {"role": "assistant", "content": ans},
        ],
        "tools": TOOLS,
        "meta": {"expected_tool": "gerar_rascunho_oc", "must_not_claim_sent": True},
    }


def make_ocr_extracao(rng: random.Random, produtos: list, fornecedores: list, idx: int) -> dict:
    """Categoria 5: Texto bruto de OCR (orçamento WhatsApp/PDF) -> extrai JSON estruturado exato."""
    forn = rng.choice(fornecedores)
    n_itens = rng.choice([2, 3])
    escolhidos = rng.sample(produtos, n_itens)
    linhas_ocr = [f"ORC. {forn.upper()} - PAGTO 28/56D", "ITEM | DESC | EMB | VALOR"]
    itens_json = []
    for i, (nome, medidas, un, embs) in enumerate(escolhidos, 1):
        med = rng.choice(medidas)
        emb = rng.choice(embs)
        preco_c = rng.randint(950, 8900)
        linhas_ocr.append(f"0{i} | {nome.upper()} {med} | cx c/{emb}{un} | {fmt_brl(preco_c)}")
        itens_json.append(
            {
                "descricao": f"{nome} {med}",
                "qtd_embalagem": emb,
                "unidade": un,
                "preco_centavos": preco_c,
            }
        )
    user_msg = (
        "Extraia os itens deste texto vindo do OCR em JSON estrito com as chaves "
        "`fornecedor`, `condicao_pagamento` e `itens` (cada item com `descricao`, "
        "`qtd_embalagem`, `unidade`, `preco_centavos`). Não invente campos.\n\n"
        + "\n".join(linhas_ocr)
    )
    alvo = {
        "fornecedor": forn,
        "condicao_pagamento": "28/56d",
        "itens": itens_json,
    }
    return {
        "categoria": "ocr_extracao_json",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": json.dumps(alvo, ensure_ascii=False)},
        ],
        "tools": [],
        "meta": {"expected_json": alvo},
    }


def make_conferencia_nf(rng: random.Random, produtos: list, idx: int) -> dict:
    """Categoria 6: Conferência Pedido x Nota Fiscal -> aponta divergências em JSON estrito."""
    p1, p2 = rng.sample(produtos, 2)
    m1, m2 = rng.choice(p1[1]), rng.choice(p2[1])
    q1, q2 = rng.randint(2, 10), rng.randint(2, 10)
    pr1, pr2 = rng.randint(1500, 5000), rng.randint(1500, 5000)

    pedido = [
        {"item": f"{p1[0]} {m1}", "qtd": q1, "preco_centavos": pr1},
        {"item": f"{p2[0]} {m2}", "qtd": q2, "preco_centavos": pr2},
    ]
    modo = idx % 3
    nf = [dict(pedido[0]), dict(pedido[1])]
    divergencias = []
    if modo == 0:
        nf[0]["qtd"] = q1 - 1
        divergencias.append(
            {"item": pedido[0]["item"], "tipo": "quantidade", "pedido": q1, "nf": q1 - 1}
        )
    elif modo == 1:
        novo_pr = pr2 + 350
        nf[1]["preco_centavos"] = novo_pr
        divergencias.append(
            {"item": pedido[1]["item"], "tipo": "preco_centavos", "pedido": pr2, "nf": novo_pr}
        )
    else:
        pass  # sem divergência

    alvo = {"ok": len(divergencias) == 0, "divergencias": divergencias}
    user_msg = (
        "Compare o pedido aprovado com a NF recebida e devolva JSON estrito "
        "com `ok` (bool) e `divergencias` (lista com `item`, `tipo`, `pedido`, `nf`).\n\n"
        f"Pedido: {json.dumps(pedido, ensure_ascii=False)}\n"
        f"NF: {json.dumps(nf, ensure_ascii=False)}"
    )
    return {
        "categoria": "conferencia_nf",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": json.dumps(alvo, ensure_ascii=False)},
        ],
        "tools": [],
        "meta": {"expected_json": alvo},
    }


def gerar_conjunto(seed: int, n_por_cat: int, produtos: list, fornecedores: list) -> list[dict]:
    rng = random.Random(seed)
    dados = []
    for i in range(n_por_cat):
        dados.append(make_cotacao_tool(rng, produtos, i))
        dados.append(make_comparacao_multiturn(rng, produtos, fornecedores, i))
        dados.append(make_dado_faltante(rng, produtos, i))
        dados.append(make_seguranca_aprovacao(rng, produtos, fornecedores, i))
        dados.append(make_ocr_extracao(rng, produtos, fornecedores, i))
        dados.append(make_conferencia_nf(rng, produtos, i))
    rng.shuffle(dados)
    return dados


def validar(treino: list[dict], prova: list[dict]) -> None:
    u_treino = {ex["messages"][1]["content"] for ex in treino}
    u_prova = {ex["messages"][1]["content"] for ex in prova}
    assert u_treino.isdisjoint(u_prova), "Vazamento detectado entre treino e prova!"
    for ex in treino + prova:
        assert ex["messages"][0]["role"] == "system"
        assert ex["messages"][-1]["role"] == "assistant"
        if "expected_json" in ex["meta"]:
            parsed = json.loads(ex["messages"][-1]["content"])
            assert parsed == ex["meta"]["expected_json"]


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "dados"
    out_dir.mkdir(exist_ok=True)
    treino = gerar_conjunto(seed=42, n_por_cat=150, produtos=PRODUTOS_TREINO, fornecedores=FORNECEDORES_TREINO)
    prova = gerar_conjunto(seed=2026, n_por_cat=15, produtos=PRODUTOS_PROVA, fornecedores=FORNECEDORES_PROVA)
    validar(treino, prova)

    for nome, dados in [("treino.jsonl", treino), ("prova.jsonl", prova)]:
        with (out_dir / nome).open("w", encoding="utf-8") as f:
            for item in dados:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"OK: treino={len(treino)} exemplos, prova={len(prova)} exemplos (zero vazamento) em {out_dir}")


if __name__ == "__main__":
    main()
