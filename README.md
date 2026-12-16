# LangChain 记忆机制实验

三个例子跑同一条对话线，只换记忆配置，看模型「记不记得」。

## 一分钟结论

**LangChain 1.x 里已经没有「Memory 类」这回事了。** `langchain.memory` 整个模块被删除，
网上那些 `ConversationBufferMemory` 的代码在当前版本会直接 `ModuleNotFoundError`。

记忆变成了两层机制，解决两个不同的问题：

| | 管什么 | 作用范围 | 默认实现 | 代价 |
|---|---|---|---|---|
| `checkpointer` | 这次对话的过程 | 一个 thread | `InMemorySaver` | 全量消息会拼进 prompt，越长越贵 |
| `store` | 关于用户的稳定事实 | 跨 thread、跨会话 | `InMemoryStore` | **不会自动进 prompt**，必须写工具去读 |

第二行那个加粗是整件事最容易误解的地方：放进 `store` 的东西模型看不见，
它只是躺在那里，等你写一个工具让它自己查。

## 三个例子

| 文件 | 配置 | 观察点 |
|---|---|---|
| `01_no_memory.py` | 什么都不给 | 每轮模型只看到 1 条消息，上一轮消失 |
| `02_short_term.py` | `checkpointer` + `thread_id` | 同一线程累积到 3 条；换线程立刻归零 |
| `03_long_term.py` | `store` + 两个工具 | 线程 B 全新开始，仍能答出线程 A 说过的事 |

## 跑法

```bash
export DOUBAO_API_KEY1=你的密钥
.venv/bin/python 01_no_memory.py
.venv/bin/python 02_short_term.py
.venv/bin/python 03_long_term.py
```

## 实测形状

下面这组数字是用假模型跑出来的（真模型答的话内容不同，但「看到几条消息」的规律完全一致）：

```
########## 01_no_memory ##########
第 1 轮答： （假模型：本次看到 1 条消息）
  这一轮的状态里有 2 条消息
第 2 轮答： （假模型：本次看到 1 条消息）
  这一轮的状态里还是 2 条消息 ← 上一轮被丢掉了

########## 02_short_term ##########
A-1： （假模型：本次看到 1 条消息）
     状态里累计 2 条消息
A-2： （假模型：本次看到 3 条消息）
     状态里累计 4 条消息 ← 变多了，说明它看得到前文
B-1： （假模型：本次看到 1 条消息）
     状态里累计 2 条消息 ← 换线程，从零开始

########## 03_long_term ##########
A-1： 好，记住了。
B-1： 你住在杭州。

=== store 里的实际内容 ===
  ('preferences', 'aniu') / city = {'value': '杭州'}
```

注意 02 里 `A-2` 是「看到 3 条」而不是「看到 4 条」：状态里存了 4 条，
但拼接给模型时，最后一条 human 消息会被算作本次输入，前面 3 条才是历史。
数字对不上不是 bug，数的是两个不同的东西。

## 三个容易踩的坑

**1. 不给 `thread_id` 就等于没有记忆。** 传了 `checkpointer` 但 `config` 里没带
`{"configurable": {"thread_id": "xxx"}}`，每次调用都会当成新会话。这个错误不报异常，
表现就是「明明配了记忆却不记得」。

**2. `store` 的值必须是 dict。** `runtime.store.put(ns, key, {"value": "杭州"})`，
不能直接 `put(ns, key, "杭州")`。取的时候是 `item.value["value"]`，第一个 value 是属性名。

**3. `InMemorySaver` 和 `InMemoryStore` 都只在内存里。** 进程一退就全没了，
所以它们适合学习和测试，不适合上线。换成持久化实现只要改一行：
`pip install langgraph-checkpoint-sqlite` 后用 `SqliteSaver`，store 用 `PostgresStore`。

## 上下文变长怎么办

`checkpointer` 会把全部历史塞进 prompt，聊久了必然爆。常见三招：

1. **裁剪**——`langchain_core.messages.trim_messages` 只保留最近 N 轮或 N 个 token
2. **摘要**——把早期对话压成一段摘要，替换掉原始消息
3. **分窗**——超出阈值就开新 thread，把关键结论写进 `store` 带走

第三种其实是把短期记忆「沉淀」成长期记忆，也是两个机制配合使用的典型方式：
对话里聊出来的稳定事实，用工具写进 `store`，下次开新会话还能捞回来。

## 已验证的环境

```
langchain 1.7.0 / langchain-core 1.9.5 / langgraph 1.3.3 / langchain-openai 1.8.10
```