"""04 · 用 LangGraph 手工搭一个「工具调用循环」（ReAct 的骨架）。

create_agent(model, tools=[...]) 编译出来的就是下面这张图，这里拆开手写一遍：

    START → chatbot ──(有 tool_calls)──→ tools ──→ chatbot ──(没有 tool_calls)──→ END

一次 invoke 中 chatbot 被调用两次：
    第 1 次：模型看到问题，返回 AIMessage(tool_calls=[multiply(12, 7)])
    第 2 次：模型看到 ToolMessage(84)，返回 AIMessage("12 乘以 7 等于 84。")

跑法：
    .venv/bin/python 04_langgraph_basic.py
"""
import os

# @tool 装饰器：把普通 Python 函数包装成 LangChain 的 Tool 对象
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# StateGraph  —— 图的构建器（builder）
# START      —— 特殊节点，表示「从哪进图」
# MessagesState —— 内置的 state 定义：只有一个字段 messages，
#                  并且已经挂好 reducer（add_messages），节点返回的新消息会被「追加」而不是覆盖
from langgraph.graph import StateGraph, START, MessagesState

# ToolNode        —— 现成的「执行工具」节点：读最后一条 AIMessage 的 tool_calls，逐个执行，返回 ToolMessage
# tools_condition —— 现成的路由函数：最后一条消息有 tool_calls 就返回 "tools"，否则返回 END
from langgraph.prebuilt import ToolNode, tools_condition


@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数相乘。"""
    # docstring 不是写给人看的注释：它会作为「工具描述」一起发给模型，
    # 模型靠这句话判断什么时候该调这个工具。类型注解 a: int, b: int 会被转成参数 schema。
    return a * b


def build_model():
    # bind_tools：返回一个「绑定了工具定义」的模型对象。
    # 它只负责告诉模型有 multiply 可用（模型可以回 tool_calls），并不执行工具；
    # 真正执行 a * b 的是图里的 tools 节点（ToolNode）。
    return ChatOpenAI(
        model="doubao-seed-2-1-lite-260915",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        api_key=os.environ.get("DOUBAO_API_KEY1"),
        temperature=0,
    ).bind_tools([multiply])


def chatbot(state: MessagesState):
    # 节点就是一个普通函数：入参是整个 state，返回值是要合并进 state 的「增量」。
    # 这里不能原地改 state，必须 return 一个新 dict。
    # state["messages"] 是到目前为止的全部消息（Human + 之前的 AI/Tool），全量交给模型。
    # 模型返回的 AIMessage 交给 add_messages 追加到列表末尾。
    return {"messages": [build_model().invoke(state["messages"])]}


# ---------- 1. 建图 ----------
# 传入 MessagesState，说明这张图的状态只有 "messages" 这一个字段（及其 reducer）
builder = StateGraph(MessagesState)

# ---------- 2. 增加节点 ----------
# add_node(名字, 函数)：名字是图里的路由标识，边要通过这个名字来连接
builder.add_node("chatbot", chatbot)
# ToolNode([multiply]) 是现成的节点类：它内部会自动遍历 tool_calls、执行对应函数、
# 把结果包成 ToolMessage 返回。不用自己写 for 循环和结果拼装。
builder.add_node("tools", ToolNode([multiply]))

# ---------- 3. 添加边 ----------
# 入口边：图一启动就直接走到 chatbot
builder.add_edge(START, "chatbot")
# 条件边：chatbot 跑完后，调 tools_condition 看最后一条消息——
#   有 tool_calls → 去 "tools" 节点
#   没有 tool_calls → 去 END（图结束）
builder.add_conditional_edges("chatbot", tools_condition)
# 回边：tools 执行完没有别的去处，只能回到 chatbot 让模型看工具结果（形成循环）
builder.add_edge("tools", "chatbot")

# ---------- 4. 编译 ----------
# compile() 把 builder 冻结成可运行的图（校验结构、准备执行）；之后再改 builder 不会影响已编译的 graph
graph = builder.compile()

# ---------- 5. 运行 ----------
# invoke 的输入要符合 state 结构：一个带 "messages" 的 dict（消息可以是 dict，框架自动转成 HumanMessage）
# 返回值是执行完之后的整个 state（不是最后一条消息），所以用 out["messages"][-1] 取最终回答
out = graph.invoke({"messages": [{"role": "user", "content": "12 乘以 7 等于多少？"}]})
print("最终回答：", out["messages"][-1].content)
for m in out["messages"]:
    print("  ", type(m).__name__, getattr(m, "content", "") or getattr(m, "tool_calls", ""))