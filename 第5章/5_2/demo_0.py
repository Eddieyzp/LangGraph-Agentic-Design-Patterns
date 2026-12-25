from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import END, StateGraph
from typing import Annotated, List, Dict, Any, TypedDict
import json

from pydantic import BaseModel
# 1. 定义状态 (State)
class AgentState(BaseModel):
    messages: Annotated[List[BaseMessage], lambda x, y: x + y]  # 消息列表，通过 lambda 进行合并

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


# 3. 定义节点 (Nodes)
# 这个节点模拟了 LLM 的 ReAct 行为：思考（Thought）并决定是否需要行动（Action）
def run_llm(state: AgentState) -> Dict[str, List[BaseMessage]]:
    """
    模拟 LLM 的 ReAct 行为。它会根据当前状态（消息历史）进行思考，
    如果需要信息（例如查询天气），它会生成一个包含 tool_calls 的 AIMessage (Action)。
    如果所有信息都已收集完毕，它会生成一个最终的 AIMessage (Thought)。
    """
    messages = state.messages
    # 在真实场景中，这里会将整个 messages 列表发送给 LLM API
    # LLM 会根据上下文决定是进行下一步思考还是调用工具
    # 为了演示，我们模拟 LLM 的决策逻辑

    # 简单逻辑：如果消息中没有 ToolMessage，说明还没调用过工具
    has_tool_message = any(isinstance(msg, ToolMessage) for msg in messages)

    if not has_tool_message:
        # 第一次思考：分析用户请求，决定调用工具
        user_message_content = ""
        for msg in messages:
            if isinstance(msg, HumanMessage):
                user_message_content = msg.content
                break

        # 模拟 LLM 分析用户请求并决定调用哪些工具
        if "上海" in user_message_content:
            simulated_llm_response = AIMessage(
                content="我需要查询上海的天气信息和生活建议。",
                tool_calls=[
                    {
                        "name": "get_weather_info",
                        "args": {"city": "上海"},
                        "id": "call_001",
                    },
                    {
                        "name": "get_weather_tips",
                        "args": {"city": "上海"},
                        "id": "call_002",
                    }
                ]
            )
            return {"messages": [simulated_llm_response]}
        elif "南京" in user_message_content:
            simulated_llm_response = AIMessage(
                content="我需要查询南京的天气信息和生活建议。",
                tool_calls=[
                    {
                        "name": "get_weather_info",
                        "args": {"city": "南京"},
                        "id": "call_003",
                    },
                    {
                        "name": "get_weather_tips",
                        "args": {"city": "南京"},
                        "id": "call_004",
                    }
                ]
            )
            return {"messages": [simulated_llm_response]}
        elif "杭州" in user_message_content:
            # 假设需要先查天气，再根据天气查建议
            simulated_llm_response = AIMessage(
                content="我需要先查询杭州的天气信息。",
                tool_calls=[
                    {
                        "name": "get_weather_info",
                        "args": {"city": "杭州"},
                        "id": "call_005",
                    }
                ]
            )
            return {"messages": [simulated_llm_response]}
        else:
            return {"messages": [AIMessage(content="抱歉，我无法处理您的请求。")]}

    else:
        # 再次思考：已经获取了工具调用结果，现在生成最终回复
        # 模拟 LLM 整合 ToolMessage 的结果并生成自然语言回复
        user_message_content = ""
        for msg in messages:
            if isinstance(msg, HumanMessage):
                user_message_content = msg.content
                break

        city = "未知城市"
        if "上海" in user_message_content:
            city = "上海"
        elif "南京" in user_message_content:
            city = "南京"
        elif "北京" in user_message_content:
            city = "杭州"

        final_reply = f"好的，已为您查询并整理了关于{city}的天气信息和生活建议。"
        return {"messages": [AIMessage(content=final_reply)]}


# 创建工具节点，LangGraph会自动处理state中的tool_calls (Observation)
tools = [get_weather_info, get_weather_tips]
tool_node = ToolNode(tools)


# 4. 定义边 (Edges) 和条件逻辑
def should_continue(state: AgentState) -> str:
    """
    判断是否还有待执行的tool_calls
    这个函数对应 ReAct 循环中的判断环节，决定是继续 Action 还是结束。
    """
    # 检查最新的消息是否包含 tool_calls
    last_message = state.messages[-1]
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        # 如果有tool_calls，说明 LLM 需要工具执行结果，下一步去执行工具 (Action)
        return "continue"
    else:
        # 如果没有tool_calls，说明 LLM 已经可以生成最终回复，结束流程
        return "end"


# 5. 构建图 (Graph)
graph_builder = StateGraph(AgentState)

# 添加节点
graph_builder.add_node("llm", run_llm)  # 模拟 LLM 的 ReAct 思考与行动决策节点
graph_builder.add_node("tools", tool_node)  # 工具执行与观察节点 (Observation)

# 设置入口节点
graph_builder.set_entry_point("llm")

# 添加边
graph_builder.add_conditional_edges(
    "llm",  # 从 llm 节点出发
    should_continue,  # 根据 should_continue 函数判断
    {
        "continue": "tools",  # 如果返回 "continue"，则跳转到 tools 节点 (Action)
        "end": END,  # 如果返回 "end"，则结束
    },
)
graph_builder.add_edge("tools", "llm")  # tools 执行完后 (Observation)，返回 llm 节点进行下一轮思考 (Thought)

# 编译图
graph = graph_builder.compile()

# 6. 执行图
if __name__ == "__main__":
    print("--- 运行 LangGraph ReAct 示例 ---")

    # 示例1：查询上海天气（一次思考，调用两个工具）
    print("\n[示例 1] ReAct - 查询上海天气:")
    initial_state_1 = {
        "messages": [
            HumanMessage(content="上海天气怎么样，有什么生活建议吗？")  # 用户输入
        ]
    }
    final_state_1 = graph.invoke(initial_state_1)
    for msg in final_state_1['messages']:
        print(f"Message Type: {type(msg).__name__}, Content: {msg.content}")
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"  -> Tool Calls (Action): {msg.tool_calls}")
        if hasattr(msg, 'tool_call_id'):
            print(f"  -> Tool Result (Observation) for ID: {msg.tool_call_id}")

    print("\n" + "=" * 50 + "\n")

    # 示例2：查询北京天气（分步思考，先查天气再查建议）
    print("[示例 2] ReAct - 查询杭州天气 (模拟分步思考):")
    # 这个例子需要修改 run_llm 函数逻辑才能完美演示分步，这里仅演示一次调用
    initial_state_2 = {
        "messages": [
            HumanMessage(content="杭州天气如何？")  # 用户输入
        ]
    }
    final_state_2 = graph.invoke(initial_state_2)
    for msg in final_state_2['messages']:
        print(f"Message Type: {type(msg).__name__}, Content: {msg.content}")
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"  -> Tool Calls (Action): {msg.tool_calls}")
        if hasattr(msg, 'tool_call_id'):
            print(f"  -> Tool Result (Observation) for ID: {msg.tool_call_id}")

    print("\n" + "=" * 50 + "\n")

    # 示例3：查询南京天气
    print("[示例 3] ReAct - 查询南京天气:")
    initial_state_3 = {
        "messages": [
            HumanMessage(content="南京今天天气如何")  # 用户输入
        ]
    }
    final_state_3 = graph.invoke(initial_state_3)
    for msg in final_state_3['messages']:
        print(f"Message Type: {type(msg).__name__}, Content: {msg.content}")
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"  -> Tool Calls (Action): {msg.tool_calls}")
        if hasattr(msg, 'tool_call_id'):
            print(f"  -> Tool Result (Observation) for ID: {msg.tool_call_id}")

    print("\n--- ReAct 示例结束 ---")
