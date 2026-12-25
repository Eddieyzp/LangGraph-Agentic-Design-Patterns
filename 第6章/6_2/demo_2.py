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
@before_model
def inject_history_before_agent(state: dict, runtime: Runtime) -> dict:
    """
    在智能体执行前动态读取并注入历史交互记录到上下文
    修复：适配langchain消息对象（而非字典）的处理逻辑
    """
    try:
        human_message = state["messages"][-1].content

        # 读取历史记录（限制最近5条，避免上下文过长）
        history_str = get_history("./memory.json", max_list=1024)
        history_list = history_str.split("[")
        topk_result = bm25_retrieve_top3(human_message,history_list)
        print(topk_result)
        print("------------")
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

    except Exception as e:
        print(f"❌ 注入历史记录失败：{str(e)}")
    return state


from rank_bm25 import BM25Okapi
import jieba
import warnings


def bm25_retrieve_top3(
        human_message: str,
        history_list: list[str],
        top_k: int = 3
) -> list[str]:
    """
    使用BM25算法从字符串列表中检索与用户提问最相似的top3内容
    :param human_message: 用户当前提问（待匹配的字符串）
    :param history_list: 历史字符串列表（待检索的数据源）
    :param top_k: 检索结果数量，默认3条
    :return: 与用户提问最相似的top3字符串列表（按相似度降序排列，无匹配则返回空列表）
    """
    # ------------- 1. 输入校验与预处理 -------------
    # 过滤历史列表中的空字符串/全空格字符串，避免无效数据
    valid_history = [h.strip() for h in history_list if isinstance(h, str) and h.strip()]
    if not valid_history:
        return []  # 无有效历史数据，返回空列表

    # 过滤用户提问的空值
    query = human_message.strip()
    if not query:
        return []  # 用户提问为空，返回空列表

    # ------------- 2. 中文分词（BM25适配中文核心步骤） -------------
    # 对历史列表每个字符串分词，构建BM25语料库
    corpus_seg = [jieba.lcut(history) for history in valid_history]
    # 对用户提问分词，作为检索词
    query_seg = jieba.lcut(query)

    # ------------- 3. BM25相似度计算与排序 -------------
    # 初始化BM25模型
    bm25 = BM25Okapi(corpus_seg)
    # 计算每个历史字符串与用户提问的相似度得分
    scores = bm25.get_scores(query_seg)

    # ------------- 4. 筛选top3相似结果（过滤相似度为0的无效匹配） -------------
    # 构建「得分-索引-原始字符串」的三元组，便于排序
    score_with_history = list(zip(scores, range(len(valid_history)), valid_history))
    # 按相似度得分降序排序
    score_with_history_sorted = sorted(score_with_history, key=lambda x: x[0], reverse=True)
    # 筛选得分>0的结果，取前top_k条
    top3_results = [
        item[2] for item in score_with_history_sorted
        if item[0] > 0  # 过滤无相似度的内容
    ][:top_k]

    return top3_results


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
    tools=None,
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