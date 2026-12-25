from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field
from typing import List, Literal, Optional


# 1. 原子模型：定义单个步骤的结构化数据（作为嵌套结构的最小子单元）
class Step(BaseModel):
    # 步骤序号，要求为整数类型，按执行顺序从1开始编排
    step: int = Field(description="步骤序号（按顺序编排，从1开始）")
    # 步骤对应的具体执行动作，要求为字符串类型，需描述清晰的操作内容
    action: str = Field(description="该步骤需要执行的具体动作")
    # 步骤执行状态，仅限指定的枚举值，默认初始状态为待执行（pending）
    status: Literal["pending", "executing", "completed", "failed"] = Field(
        default="pending",
        description="步骤执行状态，仅允许取值：pending（待执行）、executing（执行中）、completed（已完成）、failed（执行失败）"
    )


# 2. 聚合模型：定义完整计划（作为嵌套结构的父容器，包含多个原子步骤模型）
class Plan(BaseModel):
    """结构化的执行计划，包含完成目标所需的有序步骤列表"""
    # 计划唯一标识，用于区分不同计划，示例格式：plan_20251125_001
    plan_id: str = Field(description="计划唯一标识符，例如：plan_20251125_001")
    # 计划要达成的核心目标，明确计划的最终目的
    goal: str = Field(description="该计划需要达成的核心目标")
    # 计划包含的步骤列表，每个元素为Step原子模型，按执行顺序排列
    steps: List[Step] = Field(description="计划的步骤列表（每个步骤包含序号、动作、执行状态）")
    # 计划创建时间，格式为YYYY-MM-DD，默认值为2025-11-25
    create_time: str = Field(
        default="2025-11-25",
        description="计划创建时间，格式要求：年-月-日（YYYY-MM-DD）"
    )


# 3. Langgraph状态空间模型：将嵌套的Plan模型集成到工作流状态中，统一管理流程数据
class WorkflowState(BaseModel):
    """Langgraph工作流的状态空间模型，包含嵌套的计划数据和流程执行信息"""
    # 工作流当前执行的节点名称，示例：plan_generator（计划生成节点）
    current_node: str = Field(description="工作流当前执行的节点名称，例如：plan_generator")
    # 用户输入的原始查询内容，是工作流执行的初始触发条件
    user_query: str = Field(description="用户输入的原始查询语句")
    # 嵌套的计划数据模型，核心嵌套结构；计划未生成时该字段为None
    plan: Optional[Plan] = Field(default=None, description="嵌套的计划数据，未生成计划时为None")
    # 工作流执行过程中产生的错误信息，无错误时该字段为None
    error_info: Optional[str] = Field(default=None, description="工作流执行过程中的错误信息")



# 节点1：生成包含嵌套步骤的结构化计划
def generate_plan(state: WorkflowState) -> WorkflowState:
    """根据用户查询生成结构化计划，返回更新后的状态对象"""
    steps = [
        Step(step=1, action=f"分析用户需求：{state.user_query}"),
        Step(step=2, action="收集该需求相关的资料信息"),
        Step(step=3, action="制定具体的落地实施方案"),
        Step(step=4, action="审核并优化方案内容"),
        Step(step=5, action="敲定最终计划并输出结果")
    ]
    plan = Plan(
        plan_id="plan_20251125_001",
        goal=f"响应用户查询：{state.user_query}",
        steps=steps
    )
    state.plan = plan
    state.current_node = "plan_executor"
    return state


# 节点2：执行计划并更新步骤执行状态
def execute_plan(state: WorkflowState) -> WorkflowState:
    """执行已生成的计划，更新已完成步骤的状态，返回更新后的状态对象"""
    if not state.plan:
        state.error_info = "计划尚未生成"
        state.current_node = "error_handler"
        return state

    # 模拟执行前2步，标记为已完成；第3步标记为执行中
    for i in range(2):
        state.plan.steps[i].status = "completed"
    state.plan.steps[2].status = "executing"

    state.current_node = "status_updater"
    state.error_info = None
    return state


# 节点3：输出计划的当前执行状态
def update_status(state: WorkflowState) -> WorkflowState:
    """输出计划当前的执行状态信息"""
    if not state.plan:
        state.error_info = "计划尚未生成"
        state.current_node = "error_handler"
        return state

    # 提取并打印步骤状态
    step_status = [f"步骤 {step.step}：{step.status} - {step.action}" for step in state.plan.steps]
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

    # 执行流程（返回的是字典类型）
    final_state_dict = app.invoke(initial_state)

    # 关键修正：将字典转换回WorkflowState对象
    final_state = WorkflowState(**final_state_dict)

    # 正常访问plan属性并打印
    print("\n最终计划数据：\n", final_state.plan)