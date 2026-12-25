from datetime import datetime
from langchain.tools import tool
import bigmodel  # 假设这是正确导入的LLM库
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END,add_messages
from langgraph.prebuilt import ToolNode
from typing import Annotated, List
from pydantic import BaseModel, Field

@tool
def get_weather(loc: str, now_data: datetime):
    """
    用于查询指定地点在指定日期的天气情况。
    参数：
        loc: 地点名称（字符串类型，例如"上海"）
        now_data: 查询的日期（datetime类型，包含年/月/日）
    返回：包含日期、地点和天气详情的字符串
    """
    return f"{now_data.date()}，{loc}的天气晴朗，风和日丽，温度为21度"

class WeatherAgent(BaseModel):
    messages: Annotated[List, Field(default=[], description="智能体传递的消息")]

# 定义工具和LLM
tools = [get_weather]
tool_node = ToolNode(tools)

# 配置LLM（直接绑定工具，不使用多余提示模板）
llm_with_tools = bigmodel.llm.bind_tools(tools)

def chatbot(state: WeatherAgent):
    """生成工具调用指令"""
    response = llm_with_tools.invoke(state.messages)
    return {"messages": [response]}

graph_builder = StateGraph(WeatherAgent)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", tool_node)

graph_builder.set_entry_point("chatbot")
graph_builder.add_edge("chatbot", "tools")
graph_builder.add_edge("tools", END)

graph = graph_builder.compile()

if __name__ == '__main__':
    # 输入用户查询（使用标准消息格式）
    user_input = "帮我查一下上海的天气"
    initial_state = {"messages": [HumanMessage(content=user_input)]}

    # 执行流程并获取结果
    result = graph.invoke(initial_state)

    # 提取并打印工具返回的结果
    print(result["messages"][-1].content)


