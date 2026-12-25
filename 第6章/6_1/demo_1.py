
from langchain_core.tools import tool

# 1. 定义工具
@tool
def get_weather_info(city: str) -> str:
    """根据城市名称，查询当前天气状况（含温度、天气状况）"""
    weather_data = {
        "上海": "城市：上海 | 天气：晴 | 温度：18°C | 风向：东南风 | 湿度：65%",
        "南京": "城市：南京 | 天气：多云 | 温度：15°C | 风向：北风 | 湿度：70%",
        "杭州": "城市：杭州 | 天气：小雨 | 温度：12°C | 风向：西北风 | 湿度：80%",
    }
    return weather_data.get(city, f"未查询到{city}的天气信息")

@tool
def get_weather_tips(city: str) -> str:
    """根据城市名称，返回天气相关生活建议（不包含温度和天气状况）"""
    tips_data = {
        "上海": "天气晴朗，适合户外活动；紫外线较强，注意防晒；早晚温差大",
        "南京": "多云天气，适宜出行；风力不大，适合晾晒衣物；空气较干燥",
        "杭州": "有小雨，出门记得带伞；路面湿滑，注意行车安全；气温较低，适当添衣",
    }
    return tips_data.get(city, f"暂无{city}的相关天气建议")

tools = [get_weather_info,get_weather_tips]

import bigmodel
llm = bigmodel.llm


from langchain.agents import create_agent
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="你是一个有用的智能体，可以借助工具帮助用户完成任务。",
)

def chatbot(state:bigmodel.BaseAgentState):
    messages = state.messages
    reply = agent.invoke({"messages": messages})
    reply_content = (reply["messages"][-1].content)
    return {"messages": reply_content}

from langgraph.graph import StateGraph,add_messages
graph_builder = StateGraph(bigmodel.BaseAgentState)
graph_builder.add_node(chatbot)

graph_builder.set_entry_point("chatbot")

from langgraph.checkpoint.memory import InMemorySaver
memory = InMemorySaver()
graph = graph_builder.compile(checkpointer=memory)

if __name__ == '__main__':

    config = {
        "configurable": {
            "thread_id": "wx929"  # 每个用户/对话用唯一 ID，多轮对话依赖此保存历史
        }
    }
    inps = ["帮我查一下南京的天气","你能给什么建议吗？"]
    for inp in inps:
        reply = graph.invoke(input={"messages": inp},config=config)
        print(reply["messages"][-1].content)
        print("-"*50)