from langchain_core.tools import tool

# 2. 定义工具 (Tools)
@tool("get_weather_info")
def get_weather_info(city: str) -> str:
    """
    根据城市名称，查询当前天气状况
    Args:
        city (str): 城市的中文全称
    """
    weather_data = {
        "上海": "城市：上海 | 天气：晴 | 温度：18°C | 风向：东南风 | 湿度：65%",
        "南京": "城市：南京 | 天气：多云 | 温度：15°C | 风向：北风 | 湿度：70%",
        "杭州": "城市：杭州 | 天气：小雨 | 温度：12°C | 风向：西北风 | 湿度：80%",
    }
    return weather_data.get(city, f"未查询到{city}的天气信息")

@tool
def get_weather_tips(city: str) -> str:
    """
    根据城市名称，返回3条天气相关的生活建议
    Args:
        city (str): 城市的中文全称
    """
    tips_data = {
        "上海": "天气晴朗，适合户外活动；紫外线较强，注意防晒；早晚温差大",
        "南京": "多云天气，适宜出行；风力不大，适合晾晒衣物；空气较干燥",
        "杭州": "有小雨，出门记得带伞；路面湿滑，注意行车安全；气温较低，适当添衣",
    }
    return tips_data.get(city, f"暂无{city}的相关天气建议")

from langchain.agents import create_agent
import bigmodel
agent = create_agent(
    model=bigmodel.llm,
    system_prompt="你是一个智能体，可以使用工具完成任务，现在处理发来的信息内容。在需要的时候可以使用工具，在获得答案时需要对信息进行进一步处理。",
    tools=[get_weather_info, get_weather_tips]
)

result = agent.invoke({"messages":"上海天气怎么样，有什么生活建议吗？"})
result = result["messages"][-1].content
print(result)