from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, BaseMessage
from typing_extensions import TypedDict
from langchain.agents import create_agent
from langchain.agents.middleware.types import AgentState
# 替换为你实际的模型（确保是 BaseChatModel 子类，支持工具调用）
# 示例：使用 OpenAI 模型（需安装 langchain-openai）
from langchain_openai import ChatOpenAI


# 1. 工具定义（无需修改，本身正确）
@tool("get_weather_info")
def get_weather_info(city: str) -> str:
    """根据城市名称，查询当前天气状况（需传入中文全称）"""
    weather_data = {
        "上海": "城市：上海 | 天气：晴 | 温度：18°C | 风向：东南风 | 湿度：65%",
        "南京": "城市：南京 | 天气：多云 | 温度：15°C | 风向：北风 | 湿度：70%",
        "杭州": "城市：杭州 | 天气：小雨 | 温度：12°C | 风向：西北风 | 湿度：80%",
    }
    return weather_data.get(city, f"未查询到{city}的天气信息")


@tool
def get_weather_tips(city: str) -> str:
    """根据城市名称，返回3条天气相关的生活建议（需传入中文全称）"""
    tips_data = {
        "上海": "天气晴朗，适合户外活动；紫外线较强，注意防晒；早晚温差大",
        "南京": "多云天气，适宜出行；风力不大，适合晾晒衣物；空气较干燥",
        "杭州": "有小雨，出门记得带伞；路面湿滑，注意行车安全；气温较低，适当添衣",
    }
    return tips_data.get(city, f"暂无{city}的相关天气建议")


# 2. 修正状态类：继承 TypedDict，添加必要的 messages 字段
class WeatherState(AgentState, TypedDict):
    """智能体状态（必须是 TypedDict，包含 messages 和 query）"""
    query: str  # 用户查询
    messages: list[BaseMessage]  # 核心字段：存储对话、工具调用结果


# 3. 初始化模型（确保支持工具调用，替换为你的模型）
import bigmodel

llm = bigmodel.llm

# 4. 创建智能体（修正 system_prompt，移除无效占位符）
agent = create_agent(
    model=llm,
    system_prompt="""你是天气助手，负责回答用户的天气查询。
    1. 先读取状态中的 query 字段获取用户问题；
    2. 如需查询天气，调用 get_weather_info 工具；如需生活建议，调用 get_weather_tips 工具；
    3. 工具调用结果会在 messages 中，整理后用自然语言回复用户。""",
    tools=[get_weather_info, get_weather_tips],
    state_schema=WeatherState,  # 现在是兼容的 TypedDict 类型
    debug=True,  # 开启调试模式，方便查看运行日志
)

# 5. 修正调用输入：传入完整的状态（包含 query 和 messages）
inputs = {
    "query": "上海的天气是什么？",

}

try:
    result = agent.invoke(inputs)
    # 6. 提取结果（messages 最后一条是 AI 回复）
    ai_response = result["messages"][-1].content
    print("AI 回复：", ai_response)
except Exception as e:
    print(f"执行出错: {e}")
    print("尝试简化调用方式...")

    # 备用方案：使用更简单的调用方式
    try:
        # 直接使用 messages 作为输入
        simple_inputs = {
            "messages": [HumanMessage(content="上海的天气是什么？")]
        }
        result = agent.invoke(simple_inputs)
        ai_response = result["messages"][-1].content
        print("AI 回复：", ai_response)
    except Exception as e2:
        print(f"简化调用也失败: {e2}")
        print("建议检查：")
        print("1. 模型是否支持工具调用")
        print("2. 工具定义是否正确")
        print("3. 状态 schema 是否兼容")