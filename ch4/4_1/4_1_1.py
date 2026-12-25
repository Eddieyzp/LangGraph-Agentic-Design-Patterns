from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

# 定义全局状态载体：存储流程中的输入、输出和执行次数，为分支判断提供数据支持
class GraphState(BaseModel):
    input: str  # 原始输入数据（贯穿流程不变）
    output: str  # 节点处理后的累积结果
    step_count: int  # 执行步数计数器（控制循环终止）

def node_1(state: GraphState) -> GraphState:
    """第一个节点：基础处理逻辑"""
    return {
        "input": state.input,
        "output": f"处理了: {state.input}",  # 核心处理逻辑：拼接基础处理标识
        "step_count": state.step_count + 1  # 每执行一次节点，步数+1
    }

def node_2(state: GraphState) -> GraphState:
    """第二个节点：结果深化逻辑"""
    return {
        "input": state.input,
        "output": state.output + " -> 进一步处理",  # 基于上一节点结果继续加工
        "step_count": state.step_count + 1  # 步数继续累积
    }

def should_continue(state: GraphState) -> str:
    """分支决策器：根据步数判断流程走向"""
    # 步数小于3时，返回"goto_step1"触发循环；否则返回"end"终止流程
    return "goto_step1" if state.step_count < 3 else "end"

# 构建状态图：配置节点与流转规则
graph_builder = StateGraph(GraphState)
graph_builder.add_node("step1", node_1)  # 注册节点1，标识为"step1"
graph_builder.add_node("step2", node_2)  # 注册节点2，标识为"step2"

graph_builder.set_entry_point("step1")  # 设定流程入口为"step1"
graph_builder.add_edge("step1", "step2")  # 固定流转：step1执行后必走step2
# 条件流转：step2执行后，由should_continue决定走循环还是终止
graph_builder.add_conditional_edges("step2", should_continue, {"goto_step1": "step1", "end": END})

graph = graph_builder.compile()  # 编译生成可执行的状态图

# 运行图：使用stream实现流式输出（核心改造点）
initial_state = {"input": "Hello World", "output": "", "step_count": 0}  # 初始状态：输入、空输出、步数0

# 关键：调用stream方法，返回流式迭代器，实时输出每一步执行结果
steps = graph.stream(initial_state)
# 遍历迭代器，打印每一步的节点标识和对应状态
for step in steps:
    print("当前执行节点：", list(step.keys())[0])  # 提取当前执行的节点名称
    print("节点执行后状态：", list(step.values())[0])
    print("-" * 60)