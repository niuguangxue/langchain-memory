"""01 · 没有记忆时是什么样（基线）

每次 invoke 都只把当前这一句话交给模型，之前聊了什么它完全不知道。
先看清"没有记忆"的样子，才知道后面两个机制各自补了什么。

跑法：
    .venv/bin/python 01_no_memory.py
"""
import os

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI


def build_model() -> ChatOpenAI:
    return ChatOpenAI(
        model="doubao-seed-2-1-lite-260915",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        api_key=os.environ.get("DOUBAO_API_KEY1") or os.environ["DOUBAO_API_KEY"],
        temperature=0,
    )


def main() -> None:
    agent = create_agent(build_model(), tools=[])

    r = agent.invoke({"messages": [{"role": "user", "content": "我叫阿牛，记住。"}]})
    print("第 1 轮答：", r["messages"][-1].content)
    print(f"  这一轮的状态里有 {len(r['messages'])} 条消息")

    r = agent.invoke({"messages": [{"role": "user", "content": "我叫什么名字？"}]})
    print("第 2 轮答：", r["messages"][-1].content)
    print(f"  这一轮的状态里还是 {len(r['messages'])} 条消息 ← 上一轮被丢掉了")


if __name__ == "__main__":
    main()