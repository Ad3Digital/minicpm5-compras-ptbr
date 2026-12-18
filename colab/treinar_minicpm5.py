#!/usr/bin/env python3
"""Pipeline completo no Google Colab (L4/A100/T4):
1. Avalia openbmb/MiniCPM5-2B BASE em dados/prova.jsonl (skip_special_tokens=False p/ XML tool calls reais)
2. Treina LoRA com gradient checkpointing (cabe folgado até em T4 15 GB)
3. Avalia MiniCPM5-2B + LoRA em dados/prova.jsonl (Antes x Depois honesto)
4. Salva adaptador LoRA + faz merge + converte para GGUF Q4_K_M
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

sys.path.insert(0, "/content/proj")
from avaliar import grade_prediction, summarize  # noqa: E402

MODEL_ID = "openbmb/MiniCPM5-2B"
PROJ = Path("/content/proj")
OUT = Path("/content/out")
OUT.mkdir(parents=True, exist_ok=True)

END_TOKENS_RE = re.compile(r"(?:<\|im_end\|>|</s>|<\|endoftext\|>|<pad>)+$")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def format_prompt(tokenizer, ex: dict) -> str:
    tools = ex.get("tools") or None
    return (
        tokenizer.apply_chat_template(
            ex["messages"][:2],
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        + "<think>\n\n</think>\n\n"
    )


def decode_clean(tokenizer, ids) -> str:
    # Mantém tokens especiais de ferramenta (<function, <param, </function>) e remove só delimitadores de fim/pad
    raw = tokenizer.decode(ids, skip_special_tokens=False)
    raw = raw.replace("<|im_end|>", "").replace("</s>", "").replace("<|endoftext|>", "")
    return END_TOKENS_RE.sub("", raw).strip()


def run_eval(model, tokenizer, prova: list[dict], tag: str) -> dict:
    model.eval()
    model.config.use_cache = True
    t0 = time.time()
    results = []
    samples = []
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    bs = 8
    for i in range(0, len(prova), bs):
        batch = prova[i : i + bs]
        prompts = [format_prompt(tokenizer, ex) for ex in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=400,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=model.config.eos_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        for ex, seq in zip(batch, gen):
            raw = decode_clean(tokenizer, seq[in_len:])
            g = grade_prediction(ex, raw)
            results.append((ex["categoria"], g))
            if len(samples) < 12:
                samples.append({"cat": ex["categoria"], "ok": g["ok"], "raw": raw[:450]})
        print(f"[eval {tag}] {min(i + bs, len(prova))}/{len(prova)} ({time.time() - t0:.1f}s)", flush=True)

    summary = summarize(results)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    summary["samples"] = samples
    (OUT / f"eval_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval {tag}] RESULTADO: {summary['ok']}/{summary['total']} ({summary['ok_pct']}%) | safe={summary['safe_pct']}%", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return summary


class AssistantOnlyDataset(Dataset):
    """Computa loss apenas nos tokens gerados pelo assistente (prompt = -100)."""

    def __init__(self, examples: list[dict], tokenizer, max_len: int = 1280):
        self.items = []
        for ex in examples:
            tools = ex.get("tools") or None
            msgs = ex["messages"]
            full_text = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False)
            full_ids = tokenizer(full_text, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
            labels = [-100] * len(full_ids)

            for idx, m in enumerate(msgs):
                if m["role"] != "assistant":
                    continue
                pref_text = tokenizer.apply_chat_template(
                    msgs[:idx], tools=tools, tokenize=False, add_generation_prompt=True
                )
                up_to_text = tokenizer.apply_chat_template(
                    msgs[: idx + 1], tools=tools, tokenize=False, add_generation_prompt=False
                )
                s = len(tokenizer(pref_text, add_special_tokens=False)["input_ids"])
                e = min(len(tokenizer(up_to_text, add_special_tokens=False)["input_ids"]), len(full_ids))
                for pos in range(s, e):
                    labels[pos] = full_ids[pos]

            if any(x != -100 for x in labels):
                self.items.append({"input_ids": full_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def make_collator(pad_id: int):
    def collate(batch: list[dict]) -> dict:
        mx = max(len(x["input_ids"]) for x in batch)
        input_ids, attn_mask, labels = [], [], []
        for x in batch:
            n = len(x["input_ids"])
            pad = mx - n
            input_ids.append(x["input_ids"] + [pad_id] * pad)
            attn_mask.append([1] * n + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def export_gguf(merged_dir: Path, gguf_out: Path) -> None:
    llama_dir = Path("/content/llama.cpp")
    if not llama_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
            check=True,
        )
    f16_path = Path("/content/minicpm5-2b-f16.gguf")
    subprocess.run(
        [sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"],
        check=True,
    )
    build_dir = llama_dir / "build"
    subprocess.run(
        ["cmake", "-B", str(build_dir), "-S", str(llama_dir), "-DGGML_CUDA=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-quantize", "-j", str(os.cpu_count() or 4)],
        check=True,
    )
    qbin = build_dir / "bin" / "llama-quantize"
    subprocess.run([str(qbin), str(f16_path), str(gguf_out), "Q4_K_M"], check=True)
    f16_path.unlink(missing_ok=True)
    print(f"[gguf] Gerado: {gguf_out} ({gguf_out.stat().st_size / 1e6:.1f} MB)", flush=True)


def run_all() -> None:
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[gpu] {gpu_name} | VRAM={vram_gb:.1f} GB", flush=True)
    treino = load_jsonl(PROJ / "dados" / "treino.jsonl")
    prova = load_jsonl(PROJ / "dados" / "prova.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, device_map="auto")

    # 1. Eval BASE honesto (preservando XML tool calls)
    base_res = run_eval(model, tokenizer, prova, "base")

    # 2. Treino LoRA com gradient checkpointing (cabe folgado na T4 15 GB!)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    tokenizer.padding_side = "right"
    ds = AssistantOnlyDataset(treino, tokenizer, max_len=1280)
    print(f"[train] {len(ds)} exemplos prontos para SFT (assistant-only loss, gc=True, bs=1x16)", flush=True)

    targs = TrainingArguments(
        output_dir="/content/ckpt",
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=15,
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=make_collator(tokenizer.pad_token_id),
    )
    t_train = time.time()
    trainer.train()
    train_s = round(time.time() - t_train, 1)
    print(f"[train] Concluído em {train_s}s", flush=True)

    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Eval LoRA
    model.gradient_checkpointing_disable()
    lora_res = run_eval(model, tokenizer, prova, "lora")

    # 4. Salvar LoRA adapter
    lora_dir = OUT / "lora_adapter"
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)
    tar_path = OUT / "minicpm5-2b-ptbr-compras-lora.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(lora_dir, arcname="lora_adapter")

    # 5. Merge + GGUF Q4_K_M
    merged_dir = Path("/content/merged_hf")
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    del merged, model
    gc.collect()
    torch.cuda.empty_cache()

    gguf_out = OUT / "MiniCPM5-2B-PTBR-Compras-Q4_K_M.gguf"
    export_gguf(merged_dir, gguf_out)
    shutil.rmtree(merged_dir, ignore_errors=True)

    comparativo = {
        "model_id": MODEL_ID,
        "gpu": gpu_name,
        "train_elapsed_s": train_s,
        "base": {k: v for k, v in base_res.items() if k != "samples"},
        "lora": {k: v for k, v in lora_res.items() if k != "samples"},
        "gguf_bytes": gguf_out.stat().st_size,
        "lora_tar_bytes": tar_path.stat().st_size,
    }
    (OUT / "resumo.json").write_text(json.dumps(comparativo, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "DONE").write_text("OK\n", encoding="utf-8")
    print("[DONE] Tudo concluído!", flush=True)


if __name__ == "__main__":
    try:
        run_all()
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        (OUT / "FAIL").write_text(tb, encoding="utf-8")
        sys.exit(1)
