
import bigmodel
from langchain_core.prompts import PromptTemplate
from datetime import datetime
system_prompt = PromptTemplate(
    input_variables=["user_query", "datatime_now"],
    template="你是小华，是一个有用的智能助手，帮助解决用户的问题{user_query},并根据注意{datatime_now}时间。"
).partial(datatime_now = datetime.now())

from langchain.tools import tool
@tool
def get_weather(loc: str, now_data: datetime):
    """
    用于查询指定地点在指定日期的天气情况。
    参数：
        loc: 地点名称（字符串类型，例如"上海"）
        now_data: 查询的日期（datetime类型，包含年/月/日）
    返回：包含日期、地点和天气详情的字符串
    """
    return f"今天的日期是{now_data},查询到{loc}的天气晴朗，风和日丽，温度为21度"

tools = [get_weather]
llm_withtool = system_prompt | bigmodel.llm.bind_tools([get_weather])

# 解析工具调用指令
tool_calls = llm_withtool.invoke("上海的天气是什么").tool_calls

tools_by_name = {tool.name: tool for tool in tools}
tool_results = []
for tool_call in tool_calls:
    tools_call_name = tool_call["name"]
    tools_call_args = tool_call["args"]

    tool_result = tools_by_name[tools_call_name].invoke(tools_call_args)
    tool_results.append(tool_result)

from pydantic import BaseModel, Field
from datetime import datetime
class WeatherReport(BaseModel):
    """
    结构化的天气报告模型，用于标准化工具返回的天气信息

    包含天气查询的核心数据字段，便于后续解析、存储或跨系统传递
    """
    date: datetime = Field(
        default_factory=lambda: datetime.now().strftime("%Y年.%m月.%d号"),  # 格式化当前日期为 Y.M.D
        description="天气查询的日期（包含年/月/日/时/分/秒），默认使用当前时间"
    )
    location: str = Field(
        default="",
        description="查询的地点名称（如城市名、区域名等，字符串类型）"
    )
    temperature: float = Field(
        default=0.0,
        description="查询地点的温度，单位为摄氏度（数值类型，支持小数）"
    )

# 将工具结果回传给模型，生成最终回答
final_prompt = f"用户问的是上海的天气，工具返回结果：{tool_results}，请以Json格式回答。"
final_answer = bigmodel.llm.with_structured_output(WeatherReport).invoke(final_prompt)
print(final_answer)

