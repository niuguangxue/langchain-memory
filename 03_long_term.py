"""03 · 长期记忆：store

checkpointer 记的是「这次对话发生了什么」，跟着 thread 走，换线程就没了。
store 记的是「关于这个人稳定成立的事实」，按命名空间存，跨线程仍然在。

两者的分工：
    checkpointer  →  对话过程  →  thread 级  →  会自动塞进 prompt，占 token
    store         →  用户事实  →  账号级    →  不会自动进 prompt，得由工具去读

注意最后这句：store 里的东西模型是**看不见**的，必须写工具让它自己查。
这正是为什么下面要定义两个工具，而不是塞进 system_prompt。

跑法：
    .venv/bin/python 03_long_term.py
"""
import os

from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

# 命名空间用元组表示层级，相当于「表名」
NAMESPACE = ("preferences", "aniu")


def build_model() -> ChatOpenAI:
    return ChatOpenAI(
        model="doubao-seed-2-1-lite-260915",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        api_key=os.environ.get("DOUBAO_API_KEY1") or os.environ["DOUBAO_API_KEY"],
        temperature=0,
    )


# runtime: ToolRuntime 是框架自动注入的，调用方不用传。
# 从它身上拿 store，就不必把 store 塞进每个工具的闭包里。
@tool
def save_preference(key: str, value: str, runtime: ToolRuntime) -> str:
    """记住用户的一条长期偏好。key 用英文小写，例如 city、name、job。"""
    runtime.store.put(NAMESPACE, key, {"value": value})
    return f"已记住 {key}={value}"


@tool
def read_preferences(runtime: ToolRuntime) -> str:
    """读出目前记住的所有长期偏好。不知道用户信息时先调这个。"""
    items = runtime.store.search(NAMESPACE)
    if not items:
        return "还没有任何偏好记录"
    return "；".join(f"{i.key}={i.value['value']}" for i in items)


def ask(agent, text: str, thread_id: str) -> str:
    cfg = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, cfg)
    return result["messages"][-1].content


def main() -> None:
    store = InMemoryStore()
    agent = create_agent(
        build_model(),
        tools=[save_preference, read_preferences],
        checkpointer=InMemorySaver(),
        store=store,
    )

    # 线程 A：第一次见面，告诉它一些事
    print("A-1：", ask(agent, "我住在杭州，做后端开发，帮我记住。", "线程A"))

    # 线程 B：全新对话，checkpointer 里什么都没有
    print("B-1：", ask(agent, "我住在哪？", "线程B"))

    # 直接在代码里验证 store 里到底存了什么，不依赖模型
    print("\n=== store 里的实际内容 ===")
    for item in store.search(NAMESPACE):
        print(f"  {item.namespace} / {item.key} = {item.value}")


if __name__ == "__main__":
    main()