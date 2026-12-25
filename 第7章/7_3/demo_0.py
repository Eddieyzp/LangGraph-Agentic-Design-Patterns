from typing import TypedDict, Optional
from pydantic import BaseModel, ValidationError
from langgraph.graph import StateGraph, END

# 定义节点间传递的字典结构（核心：类型约束，与BaseModel共通）
class GraphStateTypedDict(TypedDict):
    user_query: str          # 必选字段，字符串类型
    tool_result: Optional[str]  # 可选字段，字符串类型
    is_finished: bool = False   # 3.10+支持默认值（类型约束延伸）

# 定义Langgraph节点：严格遵循TypedDict的类型约束处理数据
def process_query_typed(state: GraphStateTypedDict) -> GraphStateTypedDict:
    # 开发阶段：若误写键名/类型，PyCharm/mypy会即时提示（静态类型提示能力）
    state["tool_result"] = f"处理查询：{state['user_query']}"
    state["is_finished"] = True
    return state

# 构建Langgraph流程（TypedDict直接作为状态类型，适配Langgraph）
graph_typed = StateGraph(GraphStateTypedDict).add_node("process", process_query_typed).set_entry_point("process").add_edge("process", END).compile()

# 运行流程（验证类型约束：开发阶段错误会被提示，运行时无校验）
valid_input = {"user_query": "Langgraph使用教程", "is_finished": False}
result_typed = graph_typed.invoke(valid_input)
print("TypedDict流程结果：", result_typed)