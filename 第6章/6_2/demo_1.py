from langchain.agents.middleware import before_model, before_agent, after_agent
from datetime import datetime
from pydantic import BaseModel, Field
from langgraph.runtime import Runtime
from pathlib import Path
import json
from langchain_core.tools import tool
# 新增：导入langchain消息对象类型，用于判断消息角色
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import bigmodel  # 确保你的bigmodel模块已正确定义llm
from langchain.agents import create_agent


# -------------------------- 1. 修正数据模型定义 --------------------------
class ChatMemoryState(BaseModel):
    human_message: str = Field(default="", description="用户提出的问题和交流")
    AI_message: str = Field(default="", description="AI对当前问题进行回复")
    # 修正：字段类型与赋值统一为字符串，使用default_factory动态生成当前时间
    datetime_now: str = Field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        description="交互时间"
    )


# -------------------------- 2. before_agent 中间件：注入历史记录 --------------------------
@before_agent
def inject_history_before_agent(state: dict, runtime: Runtime) -> dict:
    """
    在智能体执行前动态读取并注入历史交互记录到上下文
    修复：适配langchain消息对象（而非字典）的处理逻辑
    """
    try:
        # 读取历史记录（限制最近5条，避免上下文过长）
        history_str = get_history("./memory.json", max_list=1024)

        # 构建包含历史记录的系统提示词
        base_system_prompt = """你需要结合用户的历史交互记录回答问题，必要时调用工具完成任务。
            回答需清晰准确，并严格以JSON格式回复。
            
            【用户历史交互记录】：
            {history}"""

        # 替换占位符，生成最终系统提示词
        updated_system_prompt = base_system_prompt.format(history=history_str)

        # 适配不同版本的langchain agent状态结构（核心修复点）
        if "system_prompt" in state:
            # 方式1：直接更新system_prompt字段
            state["system_prompt"] = updated_system_prompt
        elif "messages" in state:
            # 方式2：处理langchain消息对象（而非字典）
            # 过滤掉已有的SystemMessage，保留用户/AI消息
            new_messages = [msg for msg in state["messages"] if not isinstance(msg, SystemMessage)]
            # 插入新的SystemMessage（对象形式，而非字典）
            new_messages.insert(0, SystemMessage(content=updated_system_prompt))
            state["messages"] = new_messages

        print(f"✅ 成功注入历史记录：\n{history_str}\n")
    except Exception as e:
        print(f"❌ 注入历史记录失败：{str(e)}")
    return state

# -------------------------- 4. 工具定义 --------------------------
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


tools = [get_weather_info, get_weather_tips]


# -------------------------- 5. 历史记录读取函数 --------------------------
def get_history(file_path: str, max_list: int = 5) -> str:
    """
    从指定JSON文件读取历史交互记录，转为智能体可识别的文本格式
    """
    storage_file = Path(file_path)
    if not storage_file.exists():
        return "暂无历史交互记录"

    try:
        with open(storage_file, "r", encoding="utf-8") as f:
            memory_list = json.load(f) if storage_file.stat().st_size > 0 else []

        # 仅取最近max_list条记录
        recent_history = memory_list[-max_list:] if len(memory_list) > max_list else memory_list
        if not recent_history:
            return "暂无历史交互记录"

        # 格式化历史记录（让大模型清晰识别对话逻辑）
        history_str = "\n".join([
            f"[{item['datetime_now']}] 用户：{item['human_message']}\n  AI：{item['AI_message']}"
            for item in recent_history
        ])

        return history_str
    except json.JSONDecodeError:
        return "历史记录文件格式异常，无法读取"
    except Exception as e:
        return f"读取历史记录失败：{str(e)}"


# -------------------------- 6. 创建智能体（注入完整中间件） --------------------------
agent = create_agent(
    model=bigmodel.llm,
    tools=tools,
    # 基础系统提示词（历史记录由before_agent动态注入）
    system_prompt="你需要回答用户的提问，必要时调用工具完成任务。回答需清晰准确，并以JSON的格式回复。",
    # 中间件顺序：先注入历史 → 执行agent → 保存记录
    middleware=[inject_history_before_agent],
    response_format=ChatMemoryState,
)

# -------------------------- 7. 测试调用 --------------------------
if __name__ == "__main__":

    result = agent.invoke({"messages": "我之前问过防流感食谱还记得吗？是怎么做的？什么时间问的？"})
    print("调用结果：", result["structured_response"])