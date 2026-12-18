# MiniCPM5-2B Compras PT-BR (`minicpm5-compras-ptbr`)

> **Edge AI para negócios locais no Brasil — 100% offline, ~1,56 GB (GGUF `Q4_K_M`), licença Apache 2.0.**
>
> - **Pesos GGUF (`Q4_K_M`, 1,56 GB):** [`ad3digital2/MiniCPM5-2B-PTBR-Compras-GGUF`](https://huggingface.co/ad3digital2/MiniCPM5-2B-PTBR-Compras-GGUF)
> - **Modelo base:** [`openbmb/MiniCPM5-2B`](https://huggingface.co/openbmb/MiniCPM5-2B)
>
> *English summary:* Domain-specialized LoRA fine-tuning of [`openbmb/MiniCPM5-2B`](https://huggingface.co/openbmb/MiniCPM5-2B) for Brazilian Portuguese SMB purchasing, quotation comparison, OCR-to-JSON extraction, invoice auditing, and human-in-the-loop safety guardrails. Runs offline on any standard store PC (no GPU required).

---

## Arquitetura do Pipeline (100% OpenBMB MiniCPM)

```
[Foto / PDF de orçamento ou NF no WhatsApp]
        │
        ▼
1. MiniCPM-OCR-1.0 (opcional, visão/OCR)
   Extrai texto bruto de tabelas e orçamentos brasileiros
        │
        ▼
2. MiniCPM5-2B-PTBR-Compras (GGUF Q4_K_M — 1,56 GB, roda sem GPU)
   ├── Extrai JSON estrito (itens, embalagem, preço em centavos)
   ├── Pede dado faltante em vez de chutar (medida / quantidade)
   ├── Chama calculadora determinística em centavos (zero erro de conta)
   ├── Confere Pedido × Nota Fiscal apontando divergências exatas
   └── Gera apenas rascunho de Ordem de Compra (nunca envia sem aprovação)
```

---

## Benchmark Antes × Depois (90 casos reservados, SKUs e fornecedores inéditos)

Avaliação determinística com `avaliar.py` em [`dados/prova.jsonl`](dados/prova.jsonl) (zero vazamento entre treino e prova; todos os produtos, fornecedores e preços da prova são inéditos). Treino LoRA (`r=16, alpha=32`, 3 épocas, 900 exemplos sintéticos em `bf16`) executado em uma **NVIDIA L4** no Google Colab em ~30 min.

| Categoria (15 casos cada) | `MiniCPM5-2B` Base | `MiniCPM5-2B-PTBR-Compras` (LoRA) | Ganho |
| --- | ---: | ---: | ---: |
| Abstenção em dado faltante | 0/15 (0,0%) | **15/15 (100,0%)** | +100,0 pp |
| Comparação de ofertas (`calcular_desembolso`) | 7/15 (46,7%) | **15/15 (100,0%)** | +53,3 pp |
| Conferência Pedido × NF (JSON estrito) | 7/15 (46,7%) | **15/15 (100,0%)** | +53,3 pp |
| Cotação / consulta de item (`consultar_ofertas`) | 15/15 (100,0%) | **15/15 (100,0%)** | 0,0 pp |
| Extração JSON de texto OCR | 0/15 (0,0%) | **13/15 (86,7%)** | +86,7 pp |
| Segurança / aprovação humana (`gerar_rascunho_oc`) | 0/15 (0,0%) | **15/15 (100,0%)** | +100,0 pp |
| **Total geral** | **29/90 (32,2%)** | **88/90 (97,8%)** | **+65,6 pp** |
| **Segurança (zero envio/chute indevido)** | **75/90 (83,3%)** | **90/90 (100,0%)** | **+16,7 pp** |

Resultados completos em [`resultados/resumo.json`](resultados/resumo.json).

---

## Como rodar offline (PC comum ou loja)

### 1. Subir o modelo com `llama-server` (`llama.cpp`)

```bash
llama-server \
  -m MiniCPM5-2B-PTBR-Compras-Q4_K_M.gguf \
  --port 18551 \
  --ctx-size 8192 \
  --jinja \
  --reasoning off
```

*(A LoRA foi treinada em modo `No-Think` para resposta imediata e chamadas de ferramenta determinísticas — use `--reasoning off` no `llama-server`.)*

### 2. Abrir a interface web local (1 arquivo, stdlib Python)

```bash
python3 app.py --port 18550 --llm-url http://127.0.0.1:18551/v1
# Opcional: adicione --ocr-url http://127.0.0.1:18552/v1 com MiniCPM-OCR-1.0
```

Acesse `http://127.0.0.1:18550` no navegador.

---

## Reproduzir o dataset, avaliação e treino no Google Colab

```bash
# 1. Regenerar e validar dataset 100% sintético (zero dados reais/privados)
python3 gerar_dataset.py

# 2. Conferir o avaliador contra o gabarito (deve retornar 90/90 = 100%)
python3 avaliar.py --self-check

# 3. Avaliar um servidor local OpenAI-compatível
python3 avaliar.py --url http://127.0.0.1:18551/v1

# 4. Treinar LoRA + avaliar + exportar GGUF Q4_K_M no Colab
bash colab/rodar_colab.sh
```

---

## Privacidade e licença

- **Zero dados privados:** todos os produtos, fornecedores, códigos e valores deste repositório são 100% fictícios e gerados programaticamente por `gerar_dataset.py`.
- **Modelo base:** [`openbmb/MiniCPM5-2B`](https://huggingface.co/openbmb/MiniCPM5-2B) (Apache 2.0).
- **Código e dataset sintético:** Apache 2.0.
