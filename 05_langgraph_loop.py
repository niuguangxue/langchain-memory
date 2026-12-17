"""05 · 没有工具、但带「质检重试」循环的 LangGraph。

对比 04（工具循环）和之前的线性版（translate → polish）：

    04 的循环：chatbot ──tool_calls?──→ tools ──→ chatbot     （由 tools_condition 决定）
    这里     ：translate → polish → check ──不通过──→ polish   （由自己写的路由函数决定）
                                      └──通过 / 超次数──→ END

关键点：图里第一次出现「回边」——一条连回前面节点的条件边。
为了不让模型永远说「再改改」，路由函数里必须有一个硬上限（MAX_ROUNDS），否则就是死循环。

跑法：
    .venv/bin/python 05_langgraph_loop.py
"""
import operator
import os
from typing import Annotated, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

# 质检最多重试几轮；到次数不管过没过都结束（防止无限循环）
MAX_ROUNDS = 3

class State(TypedDict):
    # —— 下面三个字段是「覆盖式」：节点返回新值就替换旧值 ——
    original: str        # 输入：中文原文
    translation: str     # 中间/最终结果：英文译文
    feedback: str        # 质检意见，"" 表示通过
    rounds: int          # 已经润色了几轮（用于上限判断）

    # —— 这个是「追加式」：reducer = operator.add，两个节点返回的 list 会拼起来 ——
    # 用来观察实际走了哪些节点、走了几遍
    steps: Annotated[list[str], operator.add]

def build_model() -> ChatOpenAI:
    return ChatOpenAI(
        model="doubao-seed-2-1-lite-260915",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        api_key=os.environ.get("DOUBAO_API_KEY1"),
        temperature=0,
    )

def translate(state: State):
    """节点 1 · 把中文原文翻译成英文（只走一遍）。"""
    msg = build_model().invoke([
        {"role": "system", "content": "把用户的话翻译成英文，只输出英文。"},
        {"role": "user", "content": state["original"]},
    ])
    return {"translation": msg.content.strip(), "steps": ["translate"]}

def polish(state: State):
    """节点 2 · 润色。可能被 check 打回来走多遍，所以要看 feedback 决定这次怎么改。"""
    if state.get("feedback"):
        # 上一轮质检提了意见：把原文 + 意见一起给模型，让它按意见改
        sys_prompt = "你是一名英语润色编辑。"
        user = (
            f"英文译文：\n{state['translation']}\n\n"
            f"质检意见：{state['feedback']}\n"
            "请按意见修改，只输出修改后的英文。"
        )
    else:
        # 第一次进来，还没有质检意见：单纯润色
        sys_prompt = "把这段英文润色得更自然，只输出润色后的英文。"
        user = state["translation"]

    msg = build_model().invoke([
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user},
    ])
    return {
        "translation": msg.content.strip(),
        "rounds": state.get("rounds", 0) + 1,   # 每润色一次，轮数 +1
        "steps": ["polish"],
    }

def check(state: State):
    """节点 3 · 质检：没毛病让模型回 PASS，否则回一条中文修改意见。"""
    msg = build_model().invoke([
        {
            "role": "system",
            "content": "你是英文校对。如果这段话语法正确、表达自然，只回复 PASS；否则用中文写一条简短的修改意见。",
        },
        {"role": "user", "content": state["translation"]},
    ])
    text = msg.content.strip()
    feedback = "" if text.upper().startswith("PASS") else text   # 空字符串 = 通过
    return {"feedback": feedback, "steps": ["check"]}

def route_after_check(state: State) -> str:
    """条件边的路由函数：读 state，返回下一个节点的「名字」或 END。

    和 04 的 tools_condition 是同一个角色，只不过判断规则是我们自己写的：
        - 有质检意见 且 还没到上限  → 回 "polish" 再改一遍
        - 通过，或者已经润色了 MAX_ROUNDS 轮 → END 结束
    """
    if state.get("feedback") and state.get("rounds", 0) < MAX_ROUNDS:
        return "polish"
    return END


# ------------ 1.建图 ------------
builder = StateGraph(State)

# ---------- 2. 节点 ----------
builder.add_node("translate", translate)
builder.add_node("polish", polish)
builder.add_node("check", check)

# ---------- 3. 边 ----------
builder.add_edge(START, "translate")      # 入口
builder.add_edge("translate", "polish")   # 固定顺序
builder.add_edge("polish", "check")       # 固定顺序

# 条件边：check 跑完后，调用 route_after_check 决定去哪儿。
# 不需要像 04 那样给 tools_condition 配路径映射：路由函数的返回值直接就是节点名（"polish"）或 END。
builder.add_conditional_edges("check", route_after_check)

# ---------- 4. 编译 & 运行 ----------
graph = builder.compile()

# 先把初始 state 显式构造出来，再传给 invoke。
# TypedDict 在运行时就是一个普通 dict，`: State` 注解只是提示 + 让编辑器/类型检查帮你看字段名。
initial_state: State = {
    "original": "就这个周末嘛，我打算去瞧瞧红叶，在香山。",
    "translation": "",
    "feedback": "",
    "rounds": 0,
    "steps": [],
}

out = graph.invoke(initial_state)

print("steps :", out["steps"])          # 实际走过的节点序列，能看出循环了几次
print("rounds:", out["rounds"])         # polish 被执行了几次
print("answer:", out["translation"])

#print(graph.get_graph().draw_mermaid())  # 把图结构打成 mermaid 文本

# 正常跑一轮多半是：steps = ['translate', 'polish', 'check']，rounds = 1
# 如果模型在质检时提了意见，会看到 ['translate', 'polish', 'check', 'polish', 'check', ...]
# 最多出现 3 次 polish（= MAX_ROUNDS）