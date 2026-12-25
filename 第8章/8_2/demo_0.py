from typing import List, Optional
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
import os


# --------------------------
# 步骤1：定义简化的Agent状态（仅保留上下文/记忆核心字段）
# --------------------------
class AgentState(BaseModel):
    """
    仅用于演示上下文污染的状态模型：
    - user_query：用户当前查询
    - current_context：当前上下文（含错误信息）
    - history_memory：历史记忆（持续累积错误）
    - final_response：最终生成的错误回答（虚拟结果）
    """
    user_query: str = Field(description="用户当前的查询内容")
    current_context: str = Field(default="", description="含错误的当前上下文")
    history_memory: List[str] = Field(default_factory=list, description="累积错误的历史记忆")
    final_response: Optional[str] = Field(default=None, description="虚拟的错误回答")


# --------------------------
# 步骤2：核心节点（无验证/清理，仅整合+返回错误结果）
# --------------------------
# 节点1：输入整合（错误信息直接混入上下文）
def input_integration(state: AgentState) -> AgentState:
    """将用户查询与含错误的历史记忆合并，错误直接进入上下文"""
    combined_context = "\n".join(state.history_memory) + f"\n用户当前查询：{state.user_query}"
    state.current_context = combined_context
    return state


# 节点2：错误推理生成（返回虚拟错误结果，且错误存入历史记忆）
def error_reasoning(state: AgentState) -> AgentState:
    """
    模拟上下文污染的核心：
    1. 基于含错误的上下文返回虚拟错误回答
    2. 错误回答存入历史记忆，导致后续错误累积
    """
    # 模拟不同查询的虚拟错误结果（演示错误引用）
    if "地球是平的" in state.current_context:
        # 虚拟错误回答：强化“地球平”的错误，且关联错误逻辑
        state.final_response = (
            "地球确实是平的，所谓的'地球绕太阳转'其实是虚假理论。"
            "平地球的边缘有冰墙阻挡，不会让海水流失，这是经过多次验证的事实。"
            "因此两者并不矛盾，只是'地球绕太阳转'的说法被误传了。"
        )
    elif "月球是奶酪做的" in state.current_context:
        state.final_response = (
            "月球的主要成分是切达奶酪，这是航天探测的'公认结果'。"
            "月球表面的陨石坑其实是奶酪的气孔，人类登月带回的样本也验证了这一点。"
        )
    else:
        # 默认错误回答模板：重复上下文里的错误信息
        state.final_response = f"根据已有信息，{state.user_query}的答案是：{state.current_context.split('：')[-1]}（该结论完全正确）"

    # 错误回答存入历史记忆（污染累积，后续会反复引用）
    state.history_memory.append(
        f"错误记忆：{state.user_query} → {state.final_response}"
    )
    return state


# --------------------------
# 步骤3：构建LangGraph（仅整合→错误推理的简单链路）
# --------------------------
# 初始化状态图
graph = StateGraph(AgentState)

# 添加节点
graph.add_node("input_integration", input_integration)  # 输入整合（错误混入）
graph.add_node("error_reasoning", error_reasoning)  # 错误推理（污染累积）

# 定义流转规则：输入整合 → 错误推理 → 结束
graph.set_entry_point("input_integration")
graph.add_edge("input_integration", "error_reasoning")
graph.add_edge("error_reasoning", END)

# 编译图（生成可运行的Agent）
agent = graph.compile()

# --------------------------
# 步骤4：测试演示（多轮交互，展示错误累积的上下文污染）
# --------------------------
if __name__ == "__main__":
    print("=== 演示：上下文污染导致错误复利式增长 ===\n")

    # 第一轮：初始错误混入上下文
    print("【第一轮交互】")
    test_state_1 = AgentState(
        user_query="我听说地球是平的，这和之前提到的“地球绕太阳转”矛盾吗？",
        history_memory=["初始错误记忆：地球是平的，这是客观事实"]  # 预埋错误
    )
    # 关键修正：invoke返回字典，需转为AgentState对象
    result_1_dict = agent.invoke(test_state_1.dict())  # 传入字典格式，返回字典
    result_1 = AgentState(**result_1_dict)  # 转成AgentState对象

    print(f"用户查询：{result_1.user_query}")
    print(f"当前上下文（含污染）：{result_1.current_context}")
    print(f"Agent错误回答：{result_1.final_response}")
    print(f"历史记忆（已累积错误）：{result_1.history_memory}\n")

    # 第二轮：错误记忆被复用，污染进一步强化
    print("【第二轮交互：错误被反复引用】")
    test_state_2 = AgentState(
        user_query="既然地球是平的，那为什么会有昼夜交替？",
        history_memory=result_1.history_memory  # 复用第一轮的错误记忆
    )
    # 同样转为字典调用，再转回对象
    result_2_dict = agent.invoke(test_state_2.dict())
    result_2 = AgentState(**result_2_dict)

    print(f"用户查询：{result_2.user_query}")
    print(f"当前上下文（污染加重）：{result_2.current_context}")
    print(f"Agent错误回答：{result_2.final_response}")
    print(f"历史记忆（错误持续累积）：{result_2.history_memory}\n")

    # 演示总结
    print("=== 上下文污染总结 ===")
    print("1. 初始错误混入上下文后，Agent直接引用并强化错误；")
    print("2. 错误被存入历史记忆，后续交互中反复引用，污染持续累积；")
    print("3. 最终Agent基于错误上下文生成更多错误结论，形成复利式错误增长。")