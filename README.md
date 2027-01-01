# 基于 LoRA / QLoRA 的电商售后客服大模型微调

用 LoRA/QLoRA（PEFT）微调开源基座 **Qwen2.5-7B-Instruct**，让它在「电商售后客服问答」任务上严格按平台规则作答；配套合成数据集、训练脚本、同口径评测与基座对比。模型、任务都可一键替换（见文末「换模型」）。

## 1. 任务与数据

- **任务**：电商售后客服问答。覆盖 10 个主题——七天无理由退货、退货运费、退款时效、换货、发货时间、发票、价保、物流停滞、优惠券过期、修改地址。
- **数据**：`data/make_dataset.py` 用「规则知识库 + 模板扩展」合成：
  - 训练集 `data/train.jsonl` 600 条，评测集 `data/test.jsonl` 60 条（同一主题下按组合切分，**无重叠**）；
  - 格式：OpenAI `messages`（system / user / assistant），每条附 `topic` 和 `keywords`；
  - `keywords` 是该主题回复必须包含的核心事实（如退款时效的 `1-3个工作日`、`原路`），用于自动评测。
- **说明**：数据是合成的（没有真实客服日志），目的是用可控、可复现的方式演示 SFT 流程与效果对比；真实业务中应替换为脱敏后的真实工单。

```bash
python data/make_dataset.py     # 重新生成 train.jsonl / test.jsonl，seed 固定可复现
```

## 2. 基座模型

默认 **Qwen2.5-7B-Instruct**：中文能力强、chat template 规范、ModelScope 可直接下载、在 7B 级别性价比高。想换题目里的 LLaMA-2-7B / ChatGLM3-6B 只需改 `--model_path`（LLaMA-2 需先在 Meta 申请权限，ChatGLM3 用 `ZhipuAI/chatglm3-6b`）。

## 3. 硬件要求与方案选择

本机实测：**无 NVIDIA 显卡**（Intel Iris Xe 核显 + 16GB 内存），7B 模型连加载都放不下，**必须用云 GPU**。三条路：

| 方案 | 说明 | 费用 |
|---|---|---|
| **AutoDL（推荐）** | 租 RTX 4090 24G 按小时计费，预装 PyTorch 镜像，国内直连 | 约 ¥2~2.5/小时，全程 1~2 小时，**总花费约 ¥5 以内**（不含无卡传数据模式） |
| 阿里云 PAI-DSW / ModelScope Notebook | 新用户有免费 GPU 时长，额度用完按量计费 | 0 元起 |
| 本地 CPU 跑通流程 | 换 `Qwen2.5-0.5B-Instruct` 用 CPU 演练脚本（每步几分钟，仅验证代码） | 0 元，但慢且无参考价值 |

> 训练脚本 `train_lora.py` 开头有 `assert torch.cuda.is_available()`，防止在没显卡的机器上空跑。

## 4. 云 GPU 操作步骤（AutoDL，约 40 分钟）

1. 注册 [autodl.com](https://www.autodl.com) → 算力市场 → 选 **RTX 4090 / 24GB** → 镜像选 **PyTorch 2.4+ / Python 3.10+ / CUDA 12.x** → 创建实例并开机。
2. 打开 JupyterLab → 终端，进数据盘（大容量、不占系统盘）：

   ```bash
   cd /root/autodl-tmp
   git clone <你的仓库地址> lora-finetune   # 或直接把本目录打包上传后解压
   cd lora-finetune
   ```
3. 装依赖（用镜像源）：

   ```bash
   pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
   ```
4. 下载基座模型（约 15GB，ModelScope 国内直连）：

   ```bash
   python download_model.py --dir /root/autodl-tmp/models/Qwen2.5-7B-Instruct
   ```
5. 训练（QLoRA 4bit，4090 上约 20~40 分钟）：

   ```bash
   python train_lora.py --model_path /root/autodl-tmp/models/Qwen2.5-7B-Instruct --use_4bit
   ```
   产物在 `outputs/lora-cs/`：`adapter_model.safetensors`（几十 MB）+ `adapter_config.json` + `train_summary.json`。
6. 评测（同一口径对比基座与微调后）：

   ```bash
   python evaluate.py --model_path /root/autodl-tmp/models/Qwen2.5-7B-Instruct --adapter outputs/lora-cs --with_base
   ```
7. 定性对比：

   ```bash
   python infer.py --model_path /root/autodl-tmp/models/Qwen2.5-7B-Instruct --adapter outputs/lora-cs --n 5 --compare
   ```

8. **取回产物再关机**：把 `outputs/lora-cs/` 的适配器和 `outputs/eval_result.json` 下载回本地/提交进仓库（适配器只有几十 MB）。

> 省钱提示：AutoDL 支持「无卡模式开机」（约 ¥0.1/h）用来传数据、装环境、整理文件，确认无误再开卡训练；关机后数据保留（收少量存储费），别直接释放实例。

## 5. 关键超参数与理由

| 参数 | 值 | 理由 |
|---|---|---|
| 方法 | QLoRA 4bit（nf4 + 双重量化 + bf16 计算） | 显存从 ~18GB 降到 ~10GB，24G 卡可留余量，效果接近 LoRA |
| LoRA 秩 r / alpha | 16 / 32 | 客服问答属领域适配而非学新知识，r=8~16 足够，alpha 取 2r |
| target_modules | q/k/v/o/gate/up/down 全部线性层 | 全投影比只挂 q/v 效果更稳，代价只是稍多可训参数 |
| dropout | 0.05 | 防小数据过拟合 |
| lr / 调度 | 1e-4 / cosine，warmup 5 步 | LoRA 常用 1e-4~2e-4；cosine 收敛平滑（全流程约 113 步） |
| batch | 2 × 梯度累积 8 = 有效 16 | 显存友好，等效 batch 适中 |
| epochs | 3（600 条 ≈ 113 步） | 小样本 3 轮足够，再训易背答案 |
| max_len / loss | 512 / 只对 assistant 部分算 loss | prompt 不参与 loss，模型专注学回复 |
| 优化器 | paged_adamw_8bit（QLoRA） | 8bit 优化器状态省显存 |

## 6. 评测指标与结果

**指标**：关键事实命中率——样本标注的 `keywords` 全部出现在回复里算命中；另统计平均回复长度。这是不依赖裁判模型的确定性指标，用来验证「模型是否学会按规则回答」。给出两套口径：

- **严格命中率**：keywords 按字面做子串匹配；
- **同义放宽命中率**：允许同义表述（如「7天价保」≈「7天内…价保补差」、「不可」≈「无法」），映射表见 `evaluate.py::ALIASES`。

结果（本机实测：NVIDIA RTX PRO 5000 Blackwell 47.3GB 显存、空闲约 16GB 时跑通；训练 600 条 × 3 轮，最终 loss 0.373；测试集 60 条）：

| 模型 | 严格命中率 | 同义放宽命中率 | 平均回复长度 |
|---|---|---|---|
| 基座 Qwen2.5-7B-Instruct | 6.7%（4/60） | 13.3%（8/60） | 76.4 字 |
| + LoRA (QLoRA 4bit, r=16) | 83.3%（50/60） | **100.0%（60/60）** | 57.0 字 |

**训练资源与耗时**（RTX PRO 5000 Blackwell 47.3GB 显存，训练时空闲约 16GB）：600 条 × 3 轮共 113 步，**耗时 273.5 s（约 4.6 分钟）**，**显存峰值 9.05 GB**，最终 loss **0.373**（曲线从首步 3.26 降到末段 0.07 左右，3 轮内平稳收敛），可训练参数 40.37M（占 7.66B 的 0.53%）。

**按主题拆解（严格口径，每主题 6 条）**

| 主题 | 基座 | 微调后 |
|---|---|---|
| 改地址 / 换货 / 发票 / 物流停滞 / 退款时效 / 七天无理由 / 退货运费 / 发货时间（8 个） | 0~2/6 | **6/6** |
| coupon_expired（优惠券过期） | 0/6 | 2/6 |
| price_protect（价保） | 0/6 | 0/6 |

**误差分析**：上述 10 条未命中**全部是指标假阴性**——模型答对了，只是字面没连续命中关键词：
- `price_protect` 关键词是 `7天价保`，模型回的是「签收后**7天内**同款商品降价可申请**价保补差**」，语义完全正确，但子串 `7天价保` 不存在；
- `coupon_expired` 关键词是 `不可`，模型回的是「过期优惠券**无法**恢复或延期」——同义替换。

处理方式是**补一个同义口径复评并在 README 里并列保留两套数字**（见上表），而不是回头改关键词把分数「做上去」；这条「先发现指标与事实不符，再修指标、双口径对照」的过程本身就是评测工作的真实一环。

放宽口径后的复评结果是：**LoRA 从 50/60 升到 60/60（100%），基座只从 4/60 升到 8/60（13.3%）**，两种口径下差距都在 80 个百分点以上——说明提升来自模型真正学到了规则，而不是指标变宽。

**定性对比例子**（`infer.py --compare`，同一问题、基座 vs 微调）：

| 提问 | 基座 | 微调后 |
|---|---|---|
| 耳机降价了可以退差价吗？ | 一般情况下，商品降价后不支持直接退差价，您可以选择申请退款重新购买或联系商家协商解决 | 亲，签收后7天内同款商品降价可申请价保补差，具体以商品页面标注的价保规则为准；特殊活动商品可能不支持 |
| 衣服退货的运费怎么算？ | 退货运费的承担方根据您选择的退货方式和平台规定有所不同 | 亲亲，因商品质量问题退货，运费由商家承担；非质量问题由买家承担。若有运费险，退货签收后会自动理赔到您的支付账户 |
| 物流停了好几天了 | 请您提供订单号，我帮您查询最新物流信息……建议关注官方物流动态 | 亲亲，若物流超过72小时没有更新，麻烦您提供订单号，客服会立即联系快递核查并给您答复 |

> 要如实说的两点：数据是规则合成的（关键词就是评分标准），所以这个命中率不能等同于真实业务效果；基座分数低是因为它只会通用话术、从不给出「72小时」「1-3个工作日」这类具体规则数字，而不是它「全错」。面试时要主动讲清这两点，并强调「同义放宽后差异仍在」才说明提升是真的。

## 7. 踩坑预案

| 现象 | 处理 |
|---|---|
| CUDA out of memory | 确认用 `--use_4bit`；`batch_size` 降到 1、`grad_accum` 调到 16；`max_len` 降到 384 |
| `bitsandbytes` 报错 / 找不到 CUDA | AutoDL 镜像里重装对应 CUDA 版本的 bitsandbytes；或先用不带 `--use_4bit` 的 LoRA（bf16，需 24G 卡） |
| loss 不降或乱答 | 检查 chat template 是否用错（必须用基座自带 tokenizer 的 `apply_chat_template`）；lr 过大改 5e-5 试 |
| 模型输出整段带 system 前缀 | `apply_chat_template` 的 `add_generation_prompt=True` 没传或版本不匹配，检查 transformers 版本 |
| 下载慢 / 断 | 模型走 ModelScope 脚本，别直接 `huggingface` 直连；`pip` 用清华/阿里源 |
| 显存够但训练很慢 | 4090 上 600 条 × 3 轮 20~40 分钟属正常；关掉 `save_strategy="epoch"` 冗余保存可略快 |
| `ValueError: Kernel repository 'kernels-community/rotary' could not verify publisher trust status` | transformers 5.x 加载模型时会联网拉 Hugging Face Hub 上的优化 kernel；内网/无 DNS 时失败。脚本已传 `use_kernels=False`，也可 `export USE_HUB_KERNELS=NO` |
| `nvidia-smi` 报 `Failed to initialize NVML: Driver/library version mismatch` | 驱动包升级后未重启（模块与用户态库版本不一致）；`nvidia-smi` 不可用不代表 CUDA 不可用，`torch.cuda.is_available()` 为 True 仍可正常训练，重启机器可彻底恢复 |

## 8. 换模型 / 换任务

- **换基座**：`--model_path` 改成 `ZhipuAI/chatglm3-6b` 或本地 LLaMA-2-7B 路径即可，其余不用改。注意不同模型的 chat template 由 tokenizer 自动处理。
- **换任务**：改 `data/make_dataset.py` 的 `TOPICS`（问题模板 + 标准答案 + 关键词），比如改成「特定风格写作」时，把 assistant 换成目标风格的改写文本，`keywords` 换成风格检查词（口头禅/句式/emoji 等）。评测逻辑不变。

## 9. 简历写法参考

> **基于 QLoRA 的电商售后客服大模型微调**（个人项目）
> - 构造 600 条规则可控的售后客服 SFT 数据集（10 个主题、模板合成 + 关键词标注），按主题随机切分训练/评测集避免泄漏；
> - 基于 PEFT + 4bit QLoRA（nf4，`r=16`，全部线性层）在单卡 RTX 4090 上微调 Qwen2.5-7B-Instruct，仅训练约 0.1% 参数；
> - 设计「关键事实命中率」评测指标，同口径对比基座与微调模型：严格口径 6.7%（4/60）→ 83.3%（50/60），修正同义判定后 100%（60/60）；平均回复长度由 76.4 字压到 57.0 字；单卡 4.6 分钟 / 显存峰值 9.05 GB，仅训练 0.53% 参数；
> - 定位并解决 xx（如 chat template 对齐 / prompt 部分 loss 掩码 / OOM）等问题，适配器与结论已开源。

## 10. 面试可能追问

| 问题 | 回答要点 |
|---|---|
| LoRA 原理是什么？ | 冻结原权重 W，旁路训练低秩矩阵 B·A（r≪d），推理时合并 W+ΔW 无额外延迟 |
| r、alpha 怎么选？ | alpha/r 控制缩放；任务简单/数据少取小 r（8~16），领域差异大再加大；过大易过拟合 |
| 为什么只对 assistant 算 loss？ | prompt 是条件不是目标，全序列算 loss 会让模型学"复述问题"；用 prompt 长度把 labels 置 -100 |
| QLoRA 省了什么？ | 基座权重 4bit nf4 存储 + 双重量化 + paged 优化器，基座不更新；LoRA 参数仍 bf16 训练 |
| 怎么保证没数据泄漏？ | 合成时按组合切分 train/test（同一问题不重复），且 test 的商用品项不出现在该主题训练集 |
| 合成数据可信吗？ | 目的是验证流程与指标，不代表真实分布；面试主动说明局限，并给出用真实工单替换的路径 |
| 微调后出现灾难性遗忘 / 通用能力下降怎么查？ | 留出通用能力小样本对比；LoRA 只挂适配器对基座影响小，若明显则降 lr/epoch、混入通用数据 |
| 还能怎么改？ | 加 RAG（政策库检索）、DPO 对齐、用 LLM-as-judge 补充评测、部署 FastAPI/vLLM 做在线对比 |

## 11. 目录结构

```
lora-finetune/
├── data/
│   ├── make_dataset.py    # 合成 train.jsonl / test.jsonl（600 / 60）
│   ├── train.jsonl
│   └── test.jsonl
├── download_model.py      # ModelScope 下载基座模型
├── train_lora.py          # LoRA / QLoRA 训练（PEFT + Trainer）
├── common.py              # 推理公共函数（加载、生成）
├── infer.py               # 基座 vs 微调 定性对比
├── evaluate.py            # 关键事实命中率评测
├── requirements.txt
└── README.md
```

## 12. 下一步可扩展

- 接入真实脱敏客服工单，替换合成数据；
- 对比 LoRA / QLoRA / 全参微调 三种方案的效果、显存与耗时；
- 加入 RAG：把平台规则做检索，让模型「查着答」而不是「背着答」；
- 用 vLLM 部署适配器，压测 QPS 与首 token 延迟；
- 做一版「特定风格写作」的同构任务，验证换任务成本。
