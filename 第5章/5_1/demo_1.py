
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import END, StateGraph
from typing import Annotated, List, Dict, Any, TypedDict


# 1. 定义状态 (State)
class AgentState(TypedDict):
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
        "杭州": "城市：杭州 | 天气：小雨 | 温度：12°C | 风向：西北风 | 湿度：80%"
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
        "杭州": "有小雨，出门记得带伞；路面湿滑，注意行车安全；气温较低，适当添衣"
    }
    return tips_data.get(city, f"暂无{city}的相关天气建议")


# 3. 定义节点 (Nodes)
def call_model(state: AgentState) -> Dict[str, List[BaseMessage]]:
    """一个模拟调用LLM模型的节点"""
    messages = state["messages"]
    last_message = messages[-1]

    # 检查最新消息是否为工具调用结果 (ToolMessage)
    # 如果是，说明工具已执行，LLM现在可以根据结果生成最终回复
    if isinstance(last_message, ToolMessage):
        # 在真实场景中，LLM会根据ToolMessage的内容生成一个自然语言的总结回复
        # 这里我们简单地构造一个回复，表示已根据工具结果处理完毕
        # 为了演示，我们假设 LLM 已经处理了工具结果，并给出最终回答
        # 我们需要找到原始用户询问的城市
        user_message_content = ""
        for msg in messages:
            if isinstance(msg, HumanMessage):
                user_message_content = msg.content
                break

        # 提取城市名 (简单逻辑，实际可能需要更复杂的解析)
        city = "未知城市"
        if "上海" in user_message_content:
            city = "上海"
        elif "南京" in user_message_content:
            city = "南京"
        elif "杭州" in user_message_content:
            city = "杭州"

        final_reply = f"好的，关于{city}的天气信息和生活建议已查询完毕。"
        return {"messages": [AIMessage(content=final_reply)]}

    # 如果最新消息不是工具结果，说明这是第一次调用，需要根据用户输入决定是否调用工具
    last_message_content = getattr(last_message, 'content', '')
    if "上海" in last_message_content:
        simulated_llm_response = AIMessage(
            content="我需要查询上海的天气信息。",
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
    elif "南京" in last_message_content:
        simulated_llm_response = AIMessage(
            content="我需要查询南京的天气信息。",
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
    elif "杭州" in last_message_content:
        simulated_llm_response = AIMessage(
            content="我需要查询杭州的天气信息。",
            tool_calls=[
                {
                    "name": "get_weather_info",
                    "args": {"city": "杭州"},
                    "id": "call_005",
                },
                {
                    "name": "get_weather_tips",
                    "args": {"city": "杭州"},
                    "id": "call_006",
                }
            ]
        )
        return {"messages": [simulated_llm_response]}

    # 如果没有匹配，返回一个普通消息，表示无法处理
    return {"messages": [AIMessage(content="抱歉，我无法处理您的请求。")]}


# 创建工具节点，LangGraph会自动处理state中的tool_calls
tools = [get_weather_info, get_weather_tips]
tool_node = ToolNode(tools)


# 4. 定义边 (Edges) 和条件逻辑
def should_continue(state: AgentState) -> str:
    """
    判断是否还有待执行的tool_calls
    """
    # 检查最新的消息是否包含 tool_calls
    last_message = state["messages"][-1]
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        # 如果有tool_calls，说明模型需要工具执行结果，下一步去执行工具
        return "call_tools"
    else:
        # 如果没有tool_calls，说明模型已经可以生成最终回复，结束流程
        return END


# 5. 构建图 (Graph)
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("agent", call_model)  # 模拟LLM节点
workflow.add_node("action", tool_node)  # 工具执行节点

# 设置入口节点
workflow.set_entry_point("agent")

# 添加边
workflow.add_conditional_edges(
    "agent",  # 从 agent 节点出发
    should_continue,  # 根据 should_continue 函数判断
    {
        "call_tools": "action",  # 如果返回 "call_tools"，则跳转到 action 节点
        END: END,  # 如果返回 END，则结束
    },
)
workflow.add_edge("action", "agent")  # action 执行完后，返回 agent 节点，让LLM处理工具返回的结果

# 编译图
graph = workflow.compile()

# 6. 执行图
if __name__ == "__main__":
    print("--- 运行 LangGraph 工具调用示例 ---")

    # 示例1：查询上海天气
    print("\n[示例 1] 查询上海天气:")
    initial_state_1 = {
        "messages": [
            HumanMessage(content="上海天气怎么样")  # 用户输入
        ]
    }
    final_state_1 = graph.invoke(initial_state_1)
    for msg in final_state_1['messages']:
        print(f"Message Type: {type(msg).__name__}, Content: {msg.content}")
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"  -> Tool Calls: {msg.tool_calls}")
        if hasattr(msg, 'tool_call_id'):
            print(f"  -> Tool Call ID: {msg.tool_call_id}")

    print("\n" + "=" * 50 + "\n")

    # 示例2：查询南京天气
    print("[示例 2] 查询南京天气:")
    initial_state_2 = {
        "messages": [
            HumanMessage(content="南京今天天气如何")  # 用户输入
        ]
    }
    final_state_2 = graph.invoke(initial_state_2)
    for msg in final_state_2['messages']:
        print(f"Message Type: {type(msg).__name__}, Content: {msg.content}")
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"  -> Tool Calls: {msg.tool_calls}")
        if hasattr(msg, 'tool_call_id'):
            print(f"  -> Tool Call ID: {msg.tool_call_id}")

    print("\n" + "=" * 50 + "\n")

    # 示例3：查询杭州天气
    print("[示例 3] 查询杭州天气:")
    initial_state_3 = {
        "messages": [
            HumanMessage(content="我想知道杭州的天气情况")  # 用户输入
        ]
    }
    final_state_3 = graph.invoke(initial_state_3)
    for msg in final_state_3['messages']:
        print(f"Message Type: {type(msg).__name__}, Content: {msg.content}")
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"  -> Tool Calls: {msg.tool_calls}")
        if hasattr(msg, 'tool_call_id'):
            print(f"  -> Tool Call ID: {msg.tool_call_id}")

    print("\n--- 示例结束 ---")