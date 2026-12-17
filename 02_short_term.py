"""02 · 短期记忆：checkpointer + thread_id

checkpointer 负责「存档」，thread_id 是存档的编号。

    同一个 thread_id 的多次 invoke，会接着上次的完整状态往下走
    换一个 thread_id，就是另一条互不相干的时间线

这就是「短期记忆」：它记住的是这次对话的过程，范围限于一个 thread。
存的内容是完整的消息列表，所以聊得越久越占 token —— 这是它的代价。

跑法：
    .venv/bin/python 02_short_term.py
"""
import os

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver


def build_model() -> ChatOpenAI:
    return ChatOpenAI(
        model="doubao-seed-2-1-lite-260915",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        api_key=os.environ.get("DOUBAO_API_KEY1") or os.environ["DOUBAO_API_KEY"],
        temperature=0,
    )

def ask(agent, text: str, thread_id: str) -> list:
    """每一轮只需要传"这一句"，历史由 checkpointer 自动拼回去。"""
    cfg = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke(
         {"messages": [{"role": "user", "content": text}]},
         cfg,
     )
    return result["messages"]


def main() -> None:
    #agent = create_agent(build_model(), tools=[], checkpointer=InMemorySaver())
    with SqliteSaver.from_conn_string("checkpoints.db") as checkpointer:
        agent = create_agent(build_model(), tools=[], checkpointer=checkpointer)

        msgs = ask(agent, "我叫阿牛，记住。", "对话A")  
        print("A-1：", msgs[-1].content)
        print(f"     状态里累计 {len(msgs)} 条消息")

        msgs = ask(agent, "我叫什么名字？", "对话A")
        print("A-2：", msgs[-1].content)
        print(f"     状态里累计 {len(msgs)} 条消息 ← 变多了，说明它看得到前文")

        msgs = ask(agent, "我叫什么名字？", "对话B")
        print("B-1：", msgs[-1].content)
        print(f"     状态里累计 {len(msgs)} 条消息 ← 换线程，从零开始")

if __name__ == "__main__":
    main()