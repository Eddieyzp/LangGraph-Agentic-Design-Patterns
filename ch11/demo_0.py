


import bigmodel
from agent_moudles import web_searach_tool
llm = bigmodel.llm
tools = [web_searach_tool.search_web4query]
from pydantic import BaseModel,Field
class ResearchState(BaseModel):
    topic: str = Field(default="", description=" 研究员需开展研究的核心主题，明确研究方向与范围，为数据搜集提供靶向指引 ")
    research_data: str = Field(default="",description=" 研究员通过搜索、数据提取等工作获取的相关资料，包含事实、数据、案例等，是支撑后续创作的核心依据 ")
    article: str = Field(default="", description=" 写作者基于研究资料完成的完整文章内容，需符合任务主题与输出要求 ")

class WriterState(BaseModel):
    research_data: str = Field(default="",description=" 接收自研究员的结构化研究资料，是写作者开展文章创作的核心输入素材 ")
    article: str = Field(default="", description=" 写作者基于研究资料完成的完整文章内容，需符合任务主题与输出要求 ")

# 2. 主管 Agent 的 State
class SupervisorState(bigmodel.BaseAgentState):
    topic: str = Field(default="",description=" 多智能体协作任务的核心主题，由主管 Agent 接收并同步至研究员、写作者等下属 Agent，统一任务方向 ")
    research_data: str | None = Field(default=None,description="整合后的研究员输出成果，由主管 Agent 管控并流转至写作者 Agent，为创作提供数据支撑，未完成研究时可为空")
    article: str | None = Field(default=None,description="写作者 Agent 提交的最终文章成果，由主管 Agent 汇总存档，是整个协作任务的核心产出，任务未完成时可为空")

from langchain.agents import create_agent
research_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="你是一个有用的智能体助手.对用户传来的研究内容使用网络搜索后再回答。"
)

def research_node(state: ResearchState):
    print("--- [黑盒内部] Researcher 正在执行 ---")
    reply = research_agent.invoke({"messages":state.topic})
    topic_result = reply["messages"][-1].content
    return {"article":topic_result}

writer_agent = create_agent(
    model=llm,
    system_prompt="你是一个有用的智能体助手.对用户传来的研究资料，撰写一篇关于此主题的简短报告。"
)

def writer_node(state: WriterState):
    print("--- [黑盒内部] Writer 正在执行 ---")
    reply = writer_agent.invoke({"messages":state.article})
    article_result = reply["messages"][-1].content
    return {"article":article_result}

from langgraph.graph import StateGraph,END
supervisor_graph_builder = StateGraph(SupervisorState)
supervisor_graph_builder.add_node("research_node", research_node)
supervisor_graph_builder.add_node("write_node", writer_node)

# 流程：先研究，再写作 (简单的线性流程)
supervisor_graph_builder.set_entry_point("research_node")
supervisor_graph_builder.add_edge("research_node", "write_node")
supervisor_graph_builder.add_edge("write_node", END)
team_app_mode1 = supervisor_graph_builder.compile()

# --- 运行团队！ ---
print("--- 运行 ---")
inputs = {"topic": "简单的说下，天空为什么是蓝色的，不超过200字。"}
result = team_app_mode1.invoke(inputs)
print("\n--- 最终文章 ---")
print(result['article'])

