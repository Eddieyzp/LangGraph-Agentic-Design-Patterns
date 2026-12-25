from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field
from typing import List, Literal, Optional, TypedDict

# 1. 原子模型：TypedDict（仅类型标注，需通过字典索引访问）
class Step(TypedDict):
    step: int
    action: str
    status: Literal["pending", "executing", "completed", "failed"]

# 2. 聚合模型：TypedDict（字典类型，需通过键索引访问）
class Plan(TypedDict):
    plan_id: str
    goal: str
    steps: List[Step]
    create_time: str

# 3. Langgraph状态模型（Pydantic BaseModel，兼容字典类型的plan字段）
class WorkflowState(BaseModel):
    current_node: str = Field(description="工作流当前执行的节点名称")
    user_query: str = Field(description="用户输入的原始查询语句")
    plan: Optional[Plan] = Field(default=None, description="嵌套的计划数据（字典类型）")
    error_info: Optional[str] = Field(default=None, description="错误信息")

# 节点1：生成计划（手动传入所有TypedDict键，返回状态对象）
def generate_plan(state: WorkflowState) -> WorkflowState:
    # 手动为每个Step字典传入所有键（TypedDict无默认值）
    steps = [
        Step(step=1, action=f"分析用户需求：{state.user_query}", status="pending"),
        Step(step=2, action="收集该需求相关的资料信息", status="pending"),
        Step(step=3, action="制定具体的落地实施方案", status="pending"),
        Step(step=4, action="审核并优化方案内容", status="pending"),
        Step(step=5, action="敲定最终计划并输出结果", status="pending"),
    ]
    # 构建Plan字典（传入所有必填键）
    plan = Plan(
        plan_id="plan_20251125_001",
        goal=f"响应用户查询：{state.user_query}",
        steps=steps,
        create_time="2025-11-25"
    )
    # 更新状态对象（plan是字典类型）
    state.plan = plan
    state.current_node = "plan_executor"
    return state

# 节点2：执行计划并更新步骤状态（字典索引访问，而非点访问）
def execute_plan(state: WorkflowState) -> WorkflowState:
    """执行已生成的计划，更新已完成步骤的状态"""
    if not state.plan:  # state.plan是字典，None表示未生成
        state.error_info = "计划尚未生成"
        state.current_node = "error_handler"
        return state

    # 关键修正：字典用[]访问键，而非.属性
    # 模拟执行前2步，更新status为completed
    for i in range(2):
        state.plan["steps"][i]["status"] = "completed"
    # 第3步更新为executing
    state.plan["steps"][2]["status"] = "executing"

    state.current_node = "status_updater"
    state.error_info = None
    return state

# 节点3：输出计划执行状态（字典索引访问步骤信息）
def update_status(state: WorkflowState) -> WorkflowState:
    """输出计划当前的执行状态信息"""
    if not state.plan:
        state.error_info = "计划尚未生成"
        state.current_node = "error_handler"
        return state

    # 关键修正：遍历字典列表，用[]访问step/status/action键
    step_status = [
        f"步骤 {step['step']}：{step['status']} - {step['action']}"
        for step in state.plan["steps"]
    ]
    print("当前计划执行状态：\n" + "\n".join(step_status))

    state.current_node = "end"
    return state

# 构建Langgraph工作流
graph = StateGraph(WorkflowState)
graph.add_node("plan_generator", generate_plan)
graph.add_node("plan_executor", execute_plan)
graph.add_node("status_updater", update_status)
# 错误处理节点：返回完整的WorkflowState对象
graph.add_node("error_handler", lambda state: WorkflowState(
    current_node="end",
    user_query=state.user_query,
    plan=state.plan,
    error_info=state.error_info
))

# 设置流程流转规则
graph.set_entry_point("plan_generator")
graph.add_edge("plan_generator", "plan_executor")
graph.add_edge("plan_executor", "status_updater")
graph.add_edge("status_updater", END)
graph.add_edge("error_handler", END)

# 编译流程
app = graph.compile()

# 模拟运行流程
if __name__ == "__main__":
    # 初始化状态
    initial_state = WorkflowState(
        current_node="plan_generator",
        user_query="为初学者制定一份Langgraph学习计划"
    )

    # 执行流程（返回字典类型）
    final_state_dict = app.invoke(initial_state)

    # 转换回WorkflowState对象
    final_state = WorkflowState(**final_state_dict)

    # 打印最终计划数据（字典类型，直接输出）
    print("\n最终计划数据：\n", final_state.plan)