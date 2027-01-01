"""生成电商售后客服 SFT 数据集（规则 + 模板合成，无需外部数据）。

产出：
  data/train.jsonl  600 条训练样本
  data/test.jsonl    60 条评测样本（与训练集不重叠）

每条样本格式（OpenAI messages 风格）：
  {"messages": [{system}, {user}, {assistant}], "topic": "...", "keywords": [...]}
  keywords 用于 evaluate.py 计算「关键事实命中率」。
"""
import json
import random
from pathlib import Path

random.seed(42)

SYSTEM = "你是一名电商平台售后客服助手。回答要礼貌、准确、简洁，严格依据平台规则；信息不足时引导用户提供订单号。"

ITEMS = ["衣服", "鞋子", "耳机", "保温杯", "台灯", "书包", "手机壳", "零食"]
USER_PREF = ["", "请问", "你好，", "客服在吗，"]
ANS_PREF = ["亲，", "您好，", "亲亲，"]
ANS_SUFF = ["", "如还有疑问随时联系我们～", "祝您购物愉快～"]

TOPICS = [
    {
        "id": "return_7day",
        "kw": ["7天", "完好"],
        "questions": [
            "我买的{item}不想要了，可以退吗？",
            "{item}支持七天无理由退货吗？",
            "收到{item}后不喜欢，能申请无理由退货吗？",
            "{item}无理由退货需要满足什么条件？",
            "{item}拆封后还能七天无理由退货吗？",
        ],
        "answers": [
            "签收后7天内，商品完好、未使用且不影响二次销售的情况下支持七天无理由退货；定制类、生鲜、贴身衣物等特殊商品不支持无理由退货。",
            "支持七天无理由退货的商品需在签收后7天内申请，并保证商品完好、不影响二次销售；拆封后请确保配件齐全、无使用痕迹。",
        ],
    },
    {
        "id": "return_freight",
        "kw": ["质量问题", "买家"],
        "questions": [
            "退{item}的运费谁出？",
            "{item}有质量问题，退货邮费谁承担？",
            "我自己不喜欢{item}，退货要自己付邮费吗？",
            "{item}退货的运费怎么算？",
            "没有运费险的话，{item}退货运费是谁来承担？",
        ],
        "answers": [
            "质量问题导致的退货运费由商家承担；非质量问题（如不喜欢、拍错）的退货运费由买家承担；订单含运费险的，退货成功后自动理赔。",
            "因商品质量问题退货，运费由商家承担；非质量问题由买家承担。若有运费险，退货签收后会自动理赔到您的支付账户。",
        ],
    },
    {
        "id": "refund_time",
        "kw": ["1-3个工作日", "原路"],
        "questions": [
            "{item}退货后多久能退款？",
            "退款什么时候到账？",
            "{item}的钱多久退回来？",
            "退货退款一般几天到账？",
            "为什么{item}退款还没到账？",
        ],
        "answers": [
            "仓库签收退货后1-3个工作日完成审核，退款会原路退回；银行卡一般1-7个工作日到账，支付宝、微信通常更快。",
            "退货签收后1-3个工作日审核通过即原路退款，具体到账时间以支付渠道为准，一般不会超过7个工作日。",
        ],
    },
    {
        "id": "exchange",
        "kw": ["库存"],
        "questions": [
            "{item}我想换个尺码，可以吗？",
            "{item}能换货吗？怎么换？",
            "收到{item}尺码不合适，能不能换一个？",
            "{item}换货需要多长时间？",
            "{item}颜色不喜欢，可以换成别的颜色吗？",
        ],
        "answers": [
            "签收后7天内可申请换货，同款同尺码且有库存可直接更换；若库存不足，建议先申请退货退款再重新下单。",
            "换货需在签收后7天内申请，同款同规格有库存即可换货；无库存时建议退货退款后重新购买。",
        ],
    },
    {
        "id": "ship_time",
        "kw": ["48小时"],
        "questions": [
            "{item}什么时候发货？",
            "我下单的{item}多久能发货？",
            "拍下的{item}今天能发货吗？",
            "{item}发货时间是多久？",
            "预售的{item}什么时候发？",
        ],
        "answers": [
            "现货商品一般在下单后48小时内发出；预售商品以商品页面标注的发货时间为准。",
            "正常情况下48小时内发货，大促期间可能顺延；预售商品请以详情页标注的发货时间为准。",
        ],
    },
    {
        "id": "invoice",
        "kw": ["电子发票", "抬头"],
        "questions": [
            "买{item}能开发票吗？",
            "怎么申请发票？",
            "{item}的发票什么时候能开？",
            "可以开公司抬头的发票吗？",
            "{item}怎么开电子发票？",
        ],
        "answers": [
            "确认收货后可在订单详情页申请电子发票，填写发票抬头和税号，一般1-2个工作日发送至预留邮箱。",
            "支持开具电子发票：确认收货后在订单详情页申请，填写抬头、税号等信息，开好后会发到您的邮箱。",
        ],
    },
    {
        "id": "price_protect",
        "kw": ["7天价保"],
        "questions": [
            "{item}刚买就降价了，能补差价吗？",
            "{item}有价保吗？",
            "我买的{item}今天降价了怎么办？",
            "价保怎么申请？",
            "{item}降价了可以退差价吗？",
        ],
        "answers": [
            "订单支持7天价保，签收7天内同商品降价可申请补差价；秒杀、优惠券等特殊活动商品以页面价保规则为准。",
            "签收后7天内同款商品降价可申请价保补差，具体以商品页面标注的价保规则为准；特殊活动商品可能不支持。",
        ],
    },
    {
        "id": "logistics_stuck",
        "kw": ["72小时", "订单号"],
        "questions": [
            "{item}的物流一直不动怎么办？",
            "快递好几天没更新了，怎么回事？",
            "{item}物流信息不更新了？",
            "我的包裹卡在中转站了怎么办？",
            "{item}什么时候能到？物流停了好几天了",
        ],
        "answers": [
            "物流信息超过72小时未更新，请提供订单号联系客服，我们会向快递公司核实并跟进处理。",
            "若物流超过72小时没有更新，麻烦您提供订单号，客服会立即联系快递核查并给您答复。",
        ],
    },
    {
        "id": "coupon_expired",
        "kw": ["过期", "不可"],
        "questions": [
            "优惠券过期了还能用吗？",
            "我的券过期了能补回来吗？",
            "{item}的优惠券过期了怎么办？",
            "优惠券可以延期吗？",
            "过期的优惠券还能恢复吗？",
            "我买{item}的优惠券过期了，还能用吗？",
            "买{item}的券过期了能补回来吗？",
        ],
        "answers": [
            "优惠券过期后不可恢复或延期，建议下单前在“我的-优惠券”查看有效期；部分优惠券不可叠加使用。",
            "过期优惠券无法恢复或延期，请务必在有效期内使用；是否可叠加以券面说明为准。",
        ],
    },
    {
        "id": "change_address",
        "kw": ["未发货", "拦截"],
        "questions": [
            "我地址填错了，{item}能改地址吗？",
            "下单后还能修改收货地址吗？",
            "{item}已经发货了，地址写错了怎么办？",
            "可以帮我改一下收货地址吗？",
            "{item}的收货地址怎么修改？",
        ],
        "answers": [
            "订单未发货前可在订单详情页自行修改收货地址；已发货的请联系客服尝试拦截，能否成功以快递实际情况为准。",
            "未发货时可在订单详情页直接修改地址；若已发货，客服可协助联系快递拦截，但不保证一定成功。",
        ],
    },
]


def build_rows(topic, questions):
    rows = []
    for question in questions:
        answer = random.choice(ANS_PREF) + random.choice(topic["answers"])
        suff = random.choice(ANS_SUFF)
        if suff:
            answer = answer + suff
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
                "topic": topic["id"],
                "keywords": topic["kw"],
            }
        )
    return rows


def main():
    train, test = [], []
    for topic in TOPICS:
        # 先按「最终问句文本」去重（有些模板不含 {item}，不同组合会生成同一句话）
        texts = list(dict.fromkeys(
            f"{p}{q.format(item=it)}" for p in USER_PREF for q in topic["questions"] for it in ITEMS
        ))
        random.shuffle(texts)
        assert len(texts) >= 66, f"{topic['id']} 唯一问句只有 {len(texts)} 条，不足 66"
        train += build_rows(topic, texts[:60])
        test += build_rows(topic, texts[60:66])

    random.shuffle(train)
    random.shuffle(test)

    out = Path(__file__).resolve().parent
    for name, rows in (("train.jsonl", train), ("test.jsonl", test)):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} 条")


if __name__ == "__main__":
    main()
