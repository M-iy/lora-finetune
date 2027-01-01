"""用 ModelScope 下载基座模型到本地目录（国内网络更稳）。

用法：
  python download_model.py --model Qwen/Qwen2.5-7B-Instruct --dir /root/autodl-tmp/models/Qwen2.5-7B-Instruct
  # 也可以用 LLaMA-2-7B / ChatGLM3-6B，需先在对应平台申请权限
  python download_model.py --model ZhipuAI/chatglm3-6b --dir /root/autodl-tmp/models/chatglm3-6b
"""
import argparse

from modelscope import snapshot_download


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dir", required=True)
    args = p.parse_args()
    path = snapshot_download(args.model, local_dir=args.dir)
    print("模型已下载到:", path)


if __name__ == "__main__":
    main()
