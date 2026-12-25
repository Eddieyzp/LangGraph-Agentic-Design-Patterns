from langchain.tools import tool
from langgraph.graph import StateGraph,START,END,add_messages,MessagesState
from langgraph.prebuilt import ToolNode
import bigmodel

@tool
def get_weather(city: str) -> str:
    """
    根据输入的中文城市全称，返回该城市当前的天气信息（模拟真实接口返回）

    参数:
        city: 中文城市全称，例如"北京"、"上海"
    返回:
        包含城市、温度、天气状况的字符串
    """
    # 模拟天气接口返回，实际开发中可替换为真实API调用
    weather_data = {
        "深圳": "当前天气：晴，温度：12-20℃，风力：3级",
        "杭州": "当前天气：多云，温度：15-23℃，风力：2级"
    }
    return weather_data.get(city, f"暂未获取到{city}的天气信息")

tools = [get_weather]
llm = bigmodel.llm.bind_tools(tools)
def chatbot(state:bigmodel.BaseAgentState):
    messages = state.messages
    prompt = f"你是一个智能体，可以使用工具完成任务，现在处理发来的信息内容{messages}"
    reply = llm.invoke(prompt)
    return {"messages": reply}

tool_node = ToolNode(tools)
graph_builder = StateGraph(bigmodel.BaseAgentState)
graph_builder.add_node(chatbot)
graph_builder.add_node("tools",tool_node)

graph_builder.set_entry_point("chatbot")
graph_builder.add_edge("chatbot","tools")

graph = graph_builder.compile()

# 运行图并获取结果
result = graph.invoke({"messages":"帮我查一下深圳的天气"})

final_message = result["messages"][-1]
print(final_message.content)