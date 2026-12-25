from pydantic import BaseModel,Field
from typing import Annotated,List,Literal,Optional

import bigmodel

class TeamState(bigmodel.BaseAgentState):
    """所有智能体共享的全局状态（统一读写，支持空值初始化）"""
    topic: str  # 任务主题（必填，由用户输入）
    research_data: Optional[str] = Field(default=None, description="研究员生成的研究资料")
    article: Optional[str] = Field(default=None, description="写作者生成的最终报告")
    next_agent: str = Field(default="", description="主管决策的下一个执行智能体")

from agent_moudles import web_searach_tool
tools = [web_searach_tool.search_web4query]

from langchain.agents import create_agent
research_agent = create_agent(
    model=bigmodel.llm,
    tools=tools,
    system_prompt="你是专业研究员，仅根据任务主题，使用搜索工具，生成简洁的事实性研究资料，无需额外修饰，直接支撑报告撰写。"
)

writer_agent = create_agent(
    model=bigmodel.llm,
    system_prompt="你是一个有用的智能体助手.对用户传来的研究资料，撰写一篇关于此主题的简短报告。"
)

def researcher_node(state: TeamState) -> dict:
    print("--- 研究员正在执行：搜索并生成研究资料... ---")
    # 调用研究员智能体
    reply = research_agent.invoke({"messages": [f"任务主题：{state.topic}"]})
    research_result = reply["messages"][-1].content  # 提取研究结果

    # 关键：将结果写入全局状态的research_data，避免死循环
    return {
        "topic": state.topic,
        "research_data": research_result,  # 更新研究资料
        "article": state.article,
        "next_agent": state.next_agent
    }

def writer_node(state: TeamState) -> dict:
    print("--- 写作者正在执行：撰写报告... ---")
    # 调用写作者智能体（传入研究资料和主题）
    prompt = f"研究资料：{state.research_data}\n任务要求：不超过200字的简短报告"
    reply = writer_agent.invoke({"messages": [prompt]})
    article_result = reply["messages"][-1].content  # 提取报告结果

    # 关键：将结果写入全局状态的article，触发任务结束
    return {
        "topic": state.topic,
        "research_data": state.research_data,
        "article": article_result,  # 更新最终报告
        "next_agent": state.next_agent
    }

# 定义主管的路由工具
class Route(BaseModel):
    """选择下一步要调用的专家，或者结束"""
    next: Literal["researcher", "writer", "end"]

# 绑定工具
from langchain.agents.structured_output import ToolStrategy

def supervisor_router(state: TeamState) -> dict:
    print("--- 主管 [模式二] 正在决策... ---")
    current_topic = state.topic
    has_research = bool(state.research_data)
    has_article = bool(state.article)

    # 决策提示词（明确规则，确保格式正确）
    system_prompt = f"""你是多智能体团队的主管，严格按以下规则决策，仅返回JSON格式结果（无额外内容）：
    [当前状态]
    - 任务主题：{current_topic}
    - 是否已有研究资料: {has_research}
    - 是否已有最终报告: {has_article}
    [决策规则]
    1. 无研究资料 → 调用 'researcher'
    2. 有研究资料但无报告 → 调用 'writer'
    3. 已有最终报告 → 返回 'end'（必须小写）
    示例输出：{{"next": "researcher"}}
    """

    # 构建主管智能体
    supervisor_agent = create_agent(
        model=bigmodel.llm,
        system_prompt=system_prompt,
        response_format=ToolStrategy(schema=Route)
    )

    # 调用主管智能体（传入有效任务信息）
    reply = supervisor_agent.invoke({"messages": [f"当前任务：{current_topic}"]})
    structured_data = reply["structured_response"]
    next_step = structured_data.next
    print(f"主管决策结果：下一步执行 → {next_step}")

    # 核心修复：返回完整状态字典（LangGraph强制要求）
    return {
        "topic": state.topic,
        "research_data": state.research_data,
        "article": state.article,
        "next_agent": next_step  # 关键：将决策结果存入全局状态
    }

from langgraph.graph import StateGraph,END,START
team_graph_builder = StateGraph(TeamState)

# 添加所有节点（均为返回字典的函数节点）
team_graph_builder.add_node("supervisor_router", supervisor_router)  # 主管决策节点
team_graph_builder.add_node("researcher", researcher_node)          # 研究员节点
team_graph_builder.add_node("writer", writer_node)                  # 写作者节点

# 流程第一步：START → 主管决策节点（先执行决策，更新状态）
team_graph_builder.add_edge(START, "supervisor_router")

# 条件路由：从主管节点的输出状态中提取next_agent，作为路由键
team_graph_builder.add_conditional_edges(
    source="supervisor_router",  # 路由源节点：必须是已添加的节点
    path=lambda state: state.next_agent,  # 路由判断函数（仅提取状态中的键）
    path_map={
        "researcher": "researcher",  # 决策→研究员，执行研究员节点
        "writer": "writer",          # 决策→写作者，执行写作者节点
        "end": END                   # 决策→end，终止流程
    }
)

# 专家节点执行完成后，返回主管节点重新决策（闭环逻辑）
team_graph_builder.add_edge("researcher", "supervisor_router")
team_graph_builder.add_edge("writer", "supervisor_router")

# 编译多智能体应用
team_app_mode2 = team_graph_builder.compile()

# --- 运行团队！ ---
print("--- 运行 ---")
inputs = {"topic": "简单的说下，天空为什么是蓝色的，不超过200字。"}
result = team_app_mode2.invoke(input=inputs)

print("\n--- 最终文章 ---")
print(result['article'])
