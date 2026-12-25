from langchain_core.tools import tool
import json
from pydantic import BaseModel, Field
from langchain.agents.middleware import (  # 假设中间件从该路径导入
    LLMToolSelectorMiddleware,
    ToolRetryMiddleware,
    ToolCallLimitMiddleware
)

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

# 2. 定义输出结构
class WeatherResponse(BaseModel):
    location: str = Field(description="查询的城市名称")
    weather: str = Field(description="天气状况，如晴、雨、多云")
    temperature: str = Field(description="温度，如25℃")

# 3. 配置中间件
# 工具重试中间件：工具调用失败时自动重试（最多2次）
tool_retry = ToolRetryMiddleware(max_retries=2)

# 4. 配置带中间件的LLM（假设bigmodel.llm为基础模型）
import bigmodel
llm_with_middleware = bigmodel.llm

# 5. 创建仅依赖中间件的智能体
from langchain.agents import create_agent
agent = create_agent(
    model=llm_with_middleware,
    tools=[get_weather_info, get_weather_tips],
    system_prompt="""
    你需要回答用户的天气查询，需通过工具获取数据。
    输出必须符合WeatherResponse结构，仅返回JSON，不包含其他内容。
    """,
    middleware=[tool_retry]
)

# 6. 调用智能体
result = agent.invoke({"messages": "南京的天气是什么？"})
print(result["messages"][-1].content)

