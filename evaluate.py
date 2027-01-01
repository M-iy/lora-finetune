"""在 test.jsonl 上用「关键事实命中率」评测基座模型与 LoRA 微调模型。

指标定义：样本标注的 keywords 全部出现在回复中视为命中（关键词由数据构造脚本控制，
覆盖各条平台规则的核心事实）。这是一个可自动化、无需裁判模型的近似指标，
适合在微调前后做同口径对比。

补充：严格子串匹配会把语义正确的回复误判为未命中（如关键词「7天价保」、回复写
「签收后7天内……价保补差」；关键词「不可」、回复写「无法」）。因此同时输出两套口径：
- 严格命中率：keywords 原样子串匹配
- 放宽命中率：允许 ALIASES 中的同义表述（只对表述变体放宽，不改变事实含义）

用法（云 GPU）：
  python evaluate.py --adapter outputs/lora-cs --with_base
"""
import argparse
import json

from common import attach_adapter, generate_reply, load_base

# 关键词 -> 同义表述（任一出现即认为该关键词命中）
ALIASES = {
    "7天价保": ["7天价保", "7天内", "价保补差"],
    "不可": ["不可", "不能", "无法", "不支持"],
}


def kw_loose(reply, kw):
    return any(v in reply for v in ALIASES.get(kw, [kw]))


def score(rows, model, tokenizer):
    strict = loose = 0
    lengths, details = [], []
    for r in rows:
        reply = generate_reply(model, tokenizer, r["messages"][:-1])
        hit_strict = all(k in reply for k in r["keywords"])
        hit_loose = all(kw_loose(reply, k) for k in r["keywords"])
        strict += int(hit_strict)
        loose += int(hit_loose)
        lengths.append(len(reply))
        details.append({"topic": r["topic"], "question": r["messages"][1]["content"],
                        "keywords": r["keywords"], "reply": reply,
                        "hit": hit_strict, "hit_loose": hit_loose})
    n = len(rows)
    return strict / n, loose / n, sum(lengths) / n, details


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

    def report(name, st, lo, avg_len, det):
        print(f"{name}: 严格命中 {st:.1%} ({round(st*len(rows))}/{len(rows)}) | "
              f"同义放宽 {lo:.1%} ({round(lo*len(rows))}/{len(rows)}) | 平均回复长度 {avg_len:.1f} 字")
        return {"hit_rate": round(st, 4), "hit_rate_loose": round(lo, 4),
                "avg_len": round(avg_len, 1), "details": det}

    if args.with_base:
        st, lo, avg_len, det = score(rows, model, tokenizer)
        result["base"] = report("基座模型   ", st, lo, avg_len, det)

    model = attach_adapter(model, args.adapter)
    st, lo, avg_len, det = score(rows, model, tokenizer)
    result["lora"] = report("LoRA 微调后", st, lo, avg_len, det)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("明细已写入", args.out)


if __name__ == "__main__":
    main()
