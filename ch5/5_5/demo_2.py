from langchain.agents import create_agent
from langchain_core.tools import tool

import bigmodel
llm = bigmodel.llm

# 1. 定义工具
@tool("get_weather_info")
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

from pydantic import BaseModel,Field
class WeatherResponse(BaseModel):
    location: str = Field(description="查询的城市名称")
    weather: str = Field(description="天气状况，如晴、雨、多云")
    temperature: str = Field(description="温度，如25℃")

from pydantic import BaseModel, Field
from langgraph.graph import add_messages
from typing import List,Literal,Dict,Annotated
from langchain_core.messages import AnyMessage

class AgentState(BaseModel):
    messages:Annotated[List[AnyMessage],add_messages] = Field(default=[],description="用在Agent中跟踪状态流转的信息列表")
    loc: str
    task: str


from langgraph.runtime import Runtime
from langchain.agents.middleware import before_model
@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> dict | None:
    loc = state["loc"]
    task = state["task"]
    msg = loc + task
    print(f"即将调用模型,当前拼接的消息: {msg}")
    return {"messages":msg}  # 返回None表示继续正常流程

#采用system_prompt的意思就是需要再输入之前，对内容进行拼接好
agent = create_agent(
    model=bigmodel.llm,
    tools=tools,
    system_prompt=("""你需要回答来自于用户的提问, 在需要的时候还可以使用工具帮助你完成这些任务。回答的结果需要使用JSON格式回复
    """),
    state_schema = AgentState,
    middleware=[log_before_model],
    response_format=WeatherResponse,
)

result = agent.invoke({"loc":"南京","task":"天气是什么？"})
result_json = result["messages"][-1].content
print(result_json)
