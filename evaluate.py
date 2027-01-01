"""在 test.jsonl 上用「关键事实命中率」评测基座模型与 LoRA 微调模型。

指标定义：样本标注的 keywords 全部出现在回复中视为命中（关键词由数据构造脚本控制，
覆盖各条平台规则的核心事实）。这是一个可自动化、无需裁判模型的近似指标，
适合在微调前后做同口径对比。

用法（云 GPU）：
  python evaluate.py --adapter outputs/lora-cs --with_base
"""
import argparse
import json

from common import attach_adapter, generate_reply, load_base


def score(rows, model, tokenizer):
    hits, lengths, details = 0, [], []
    for r in rows:
        reply = generate_reply(model, tokenizer, r["messages"][:-1])
        ok = all(k in reply for k in r["keywords"])
        hits += int(ok)
        lengths.append(len(reply))
        details.append({"topic": r["topic"], "question": r["messages"][1]["content"],
                        "keywords": r["keywords"], "reply": reply, "hit": ok})
    return hits / len(rows), sum(lengths) / len(lengths), details


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--adapter", default="outputs/lora-cs")
    p.add_argument("--test_file", default="data/test.jsonl")
    p.add_argument("--with_base", action="store_true")
    p.add_argument("--out", default="outputs/eval_result.json")
    args = p.parse_args()

    rows = [json.loads(l) for l in open(args.test_file, encoding="utf-8")]
    tokenizer, model = load_base(args.model_path)
    result = {}

    if args.with_base:
        hit, avg_len, det = score(rows, model, tokenizer)
        result["base"] = {"hit_rate": round(hit, 4), "avg_len": round(avg_len, 1), "details": det}
        print(f"基座模型   : 关键事实命中率 {hit:.1%} ({int(hit * len(rows))}/{len(rows)}), 平均回复长度 {avg_len:.1f} 字")

    model = attach_adapter(model, args.adapter)
    hit, avg_len, det = score(rows, model, tokenizer)
    result["lora"] = {"hit_rate": round(hit, 4), "avg_len": round(avg_len, 1), "details": det}
    print(f"LoRA 微调后: 关键事实命中率 {hit:.1%} ({int(hit * len(rows))}/{len(rows)}), 平均回复长度 {avg_len:.1f} 字")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("明细已写入", args.out)


if __name__ == "__main__":
    main()
