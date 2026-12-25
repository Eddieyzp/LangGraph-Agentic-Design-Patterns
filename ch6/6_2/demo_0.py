from langchain.agents.middleware import before_model
from datetime import datetime

from pydantic import BaseModel,Field
class ChatMemoryState(BaseModel):
    human_message: str = Field(default="",description="用户提出的问题和交流")
    AI_message:str = Field(default="",description="AI对当前问题进行回复")
    datetime_now:datetime = (datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

from langgraph.runtime import Runtime
from langchain.agents.middleware import after_agent
from langchain.agents.middleware import before_agent,before_model

from pathlib import Path
import json
# -------------------------- 2. 补充 log_after_agent 存储逻辑 --------------------------
@after_agent
def log_after_agent(state: ChatMemoryState | dict, runtime: Runtime):
    state = state["structured_response"]
    try:

        human_msg = state.human_message
        ai_msg = state.AI_message
        dt_now = state.datetime_now

        # 构造存储数据（确保 datetime 转为字符串）
        storage_data = {
            "human_message": human_msg,
            "AI_message": ai_msg,
            "datetime_now": dt_now.strftime("%Y-%m-%d %H:%M:%S") if isinstance(dt_now, datetime) else dt_now
        }

        # 4. 标准JSON数组存储（支持正常解析）
        storage_file = Path("./memory.json")
        if storage_file.exists():
            # 读取已有数据（JSON数组）
            with open(storage_file, "r", encoding="utf-8") as f:
                try:
                    memory_list = json.load(f)  # 加载已有数组
                except json.JSONDecodeError:
                    memory_list = []  # 若文件损坏，重置为空数组
        else:
            memory_list = []  # 新文件初始化数组

        # 5. 追加新记录并写入（保持JSON数组格式）
        memory_list.append(storage_data)
        with open(storage_file, "w", encoding="utf-8") as f:
            json.dump(memory_list, f, ensure_ascii=False, indent=2)  # indent=2 格式化显示，便于阅读

        print(f"✅ 交互记录已追加到 {storage_file}")
        print(f"📝 新增记录：{json.dumps(storage_data, ensure_ascii=False, indent=2)}\n")

    except Exception as e:
        print(f"❌ 存储失败：{str(e)}")

    return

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


# 2. 补全get_history函数：读取硬存储中的历史交互记录
def get_history(file_path: str,max_list = 1024) -> str:
    """
    从指定JSON文件读取历史交互记录，转为智能体可识别的文本格式
    :param file_path: 历史记录存储文件路径
    :return: 格式化后的历史记录字符串（空字符串表示无记录）
    """
    storage_file = Path(file_path)
    # 处理文件不存在的情况
    if not storage_file.exists():
        return "暂无历史交互记录"
    try:
        # 读取JSON数组格式的历史记录
        with open(storage_file, "r", encoding="utf-8") as f:
            memory_list = json.load(f) if storage_file.stat().st_size > 0 else []
        # 控制预载入范围：仅取最近5条记录，避免冗余
        recent_history = memory_list[-max_list:] if len(memory_list) > max_list else memory_list
        # 格式化历史记录（让大模型清晰识别用户与AI的对话逻辑）
        history_str = "\n".join([
            f"用户：{item['human_message']} | AI：{item['AI_message']}（{item['datetime_now']}）"
            for item in recent_history
        ])
        return history_str if history_str else "暂无历史交互记录"
    except json.JSONDecodeError:
        # 处理文件损坏场景
        return "历史记录文件格式异常，无法读取"
    except Exception as e:
        return f"读取历史记录失败：{str(e)}"



import bigmodel
from langchain.agents import create_agent
agent = create_agent(
    model=bigmodel.llm,
    tools=[get_weather_info, get_weather_tips],
    system_prompt=f"""你有关于用户的记忆{get_history('./memory.json')}，你需要回答用户的提问，必要时调用工具完成任务。回答需清晰准确,并以JSON的格式回复。""",
    middleware=[log_after_agent],
    response_format=ChatMemoryState,
)

# 6. 调用智能体
result = agent.invoke({"messages": "我查询过哪里的天气，天气情况如何"})
print(result["structured_response"])





