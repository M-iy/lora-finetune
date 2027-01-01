"""使用 LoRA / QLoRA 微调开源大模型（默认 Qwen2.5-7B-Instruct）。

用法（在带有 CUDA 显卡的机器上，例如 AutoDL RTX 4090 24G）：
  # QLoRA（4bit，显存 ~10G，推荐 24G 及以下显卡）
  python train_lora.py --use_4bit

  # LoRA（bf16，显存 ~16-18G，24G 显卡可跑）
  python train_lora.py

  模型可直接写 Hugging Face / ModelScope 的模型 id，也可写本地路径：
  python train_lora.py --model_path /root/autodl-tmp/models/Qwen2.5-7B-Instruct --use_4bit
"""
import argparse
import json
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--train_file", default="data/train.jsonl")
    p.add_argument("--output_dir", default="outputs/lora-cs")
    p.add_argument("--use_4bit", action="store_true", help="开启 QLoRA（4bit 量化加载）")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_samples", type=int, default=0, help=">0 时只取前 N 条，用于快速冒烟")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_features(example, tokenizer, max_len):
    """把 messages 拼成 chat 模板文本，并只对 assistant 回复部分计算 loss。"""
    msgs = example["messages"]
    full_text = tokenizer.apply_chat_template(msgs, tokenize=False)
    prompt_text = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    input_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    labels = list(input_ids)
    n = min(len(prompt_ids), len(labels))
    labels[:n] = [-100] * n

    input_ids = input_ids[:max_len]
    labels = labels[:max_len]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "未检测到 CUDA 显卡。7B 模型微调需要 NVIDIA GPU，请使用 AutoDL 等云 GPU 或改小模型。"
    torch.manual_seed(args.seed)
    bf16_ok = torch.cuda.is_bf16_supported()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"[1/4] 加载模型 {args.model_path} (use_4bit={args.use_4bit})")
    load_kwargs = dict(
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.bfloat16 if bf16_ok else torch.float16,
        use_kernels=False,  # transformers 5.x 默认联网拉 Hub kernels，离线/内网环境会报 trust 错误
    )
    if args.use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16_ok else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model_path, **load_kwargs)
    model.config.use_cache = False

    if args.use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    print("[2/4] 处理数据")
    ds = load_dataset("json", data_files={"train": args.train_file})["train"]
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    ds = ds.map(
        lambda x: build_features(x, tokenizer, args.max_len),
        remove_columns=[c for c in ds.column_names if c not in ("input_ids", "labels", "attention_mask")],
        desc="tokenize",
    )
    print(f"训练样本数: {len(ds)}")

    print("[3/4] 开始训练")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=bf16_ok,
        fp16=not bf16_ok,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit" if args.use_4bit else "adamw_torch",
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    last_log = trainer.state.log_history[-1]
    peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None

    print("[4/4] 保存 LoRA 适配器")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "base_model": args.model_path,
                "use_4bit": args.use_4bit,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "lr": args.lr,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "samples": len(ds),
                "final_loss": last_log.get("train_loss"),
                "train_runtime_s": last_log.get("train_runtime"),
                "peak_mem_gb": peak_gb,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("完成，适配器已保存到", args.output_dir)
    print(f"训练耗时 {last_log.get('train_runtime')} s, 显存峰值 {peak_gb} GB, 最终 loss {last_log.get('train_loss')}")


if __name__ == "__main__":
    main()
