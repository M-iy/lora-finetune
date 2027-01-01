"""对比基座模型与 LoRA 微调后的回复效果。

用法（在云 GPU 上）：
  python infer.py --adapter outputs/lora-cs --n 5
  python infer.py --adapter outputs/lora-cs --n 5 --compare
"""
import argparse
import json

from common import attach_adapter, generate_reply, load_base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--adapter", default="outputs/lora-cs")
    p.add_argument("--test_file", default="data/test.jsonl")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--compare", action="store_true", help="同一问题同时输出基座与微调模型的结果")
    args = p.parse_args()

    rows = [json.loads(l) for l in open(args.test_file, encoding="utf-8")][: args.n]
    tokenizer, model = load_base(args.model_path)

    if args.compare:
        print(">> 先跑基座模型")
        for r in rows:
            reply = generate_reply(model, tokenizer, r["messages"][:-1])
            print(f"\n[Q] {r['messages'][1]['content']}\n[基座] {reply}")
        model = attach_adapter(model, args.adapter)
        print("\n>> 再跑 LoRA 微调模型")
        for r in rows:
            reply = generate_reply(model, tokenizer, r["messages"][:-1])
            print(f"\n[Q] {r['messages'][1]['content']}\n[LoRA] {reply}")
        return

    model = attach_adapter(model, args.adapter)
    for r in rows:
        reply = generate_reply(model, tokenizer, r["messages"][:-1])
        print(f"\n[Q] {r['messages'][1]['content']}\n[LoRA] {reply}")


if __name__ == "__main__":
    main()
