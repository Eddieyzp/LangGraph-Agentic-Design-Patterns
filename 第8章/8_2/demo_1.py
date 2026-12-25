from pydantic import BaseModel, Field
from typing import List,Annotated
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage,AnyMessage,AIMessage
from langchain_core.prompts import PromptTemplate
from langgraph.graph import END, START, StateGraph, MessagesState,add_messages
from langchain.tools import tool

from agent_moudles import web_searach_tool
# Tavily for real-time web search
tavily_search = web_searach_tool.search_web4query

class ScratchpadState(BaseModel):
    """Agent state with an additional scratchpad field for saving intermediate notes."""
    scratchpad: str = Field(description="The scratchpad for storing notes")
    messages:Annotated[List[AnyMessage],add_messages] = Field(default_factory=list)

@tool
def WriteToScratchpad(notes: str) -> str:
    """Tool to write notes into the scratchpad memory."""
    return notes  # 返回写入的笔记内容

@tool
def ReadFromScratchpad(reasoning: str) -> str:
    """Tool to read previously saved notes from the scratchpad."""
    return reasoning  # 返回读取理由（实际应返回笔记，此处结合tool_node逻辑处理）


tools = [ReadFromScratchpad, WriteToScratchpad, tavily_search]
tools_by_name = {tool.name: tool for tool in tools}

import bigmodel
llm_bind_tools = bigmodel.llm.bind_tools(tools)

# --------------------------
# 4. 修复：Prompt模板（修正变量位置，优化格式）
# --------------------------
scratchpad_prompt = """你是一名高级研究助手，可使用网络搜索功能和用于记笔记的持久化草稿本（Scratchpad）。你的研究工作流程如下：
1. 查看草稿本：查找与当前任务相关的已有笔记；
2. 制定研究计划：深入分析任务需求，拟定详细的研究计划大纲；
3. 写入草稿本：将制定好的计划及初步研究发现保存至草稿本；
4. 使用搜索工具：通过搜索工具查询所需信息；
5. 更新草稿本：将新获取的搜索结果补充至笔记中；
6. 迭代优化：根据实际研究进展，按需重复上述步骤；
7. 完成任务：整合所有收集到的信息，呈现最终成果。

当前对话历史：{messages}

可用工具：
- WriteToScratchpad（写入草稿本）
- ReadFromScratchpad（读取草稿本）
- search_web4query（网络搜索工具）
"""
prompt = PromptTemplate.from_template(scratchpad_prompt)


# --------------------------
# 5. 修复：LLM调用节点（返回符合State结构的字典）
# --------------------------
def llm_call(state: ScratchpadState) -> dict:
    """LLM调用节点：生成响应（含工具调用），返回符合ScratchpadState的字典"""
    # 拼接Prompt + 调用LLM
    prompt_chain = prompt | llm_bind_tools
    llm_response = prompt_chain.invoke({"messages": state.messages})

    # 返回格式：必须包含messages和scratchpad（保持scratchpad不变，除非工具修改）
    return {
        "messages": [llm_response],  # 追加到messages列表
        "scratchpad": state.scratchpad  # 暂不修改草稿本，工具节点处理
    }


# --------------------------
# 6. 修复：工具调用节点（属性访问state，修正返回格式）
# --------------------------
def tool_node(state: ScratchpadState) -> dict:
    """工具调用节点：执行工具调用，更新草稿本/消息"""
    tool_messages = []
    new_scratchpad = state.scratchpad  # 初始化草稿本为当前值

    # 遍历最后一条消息中的工具调用
    last_msg = state.messages[-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        for tool_call in last_msg.tool_calls:
            tool_func = tools_by_name.get(tool_call["name"])
            if not tool_func:
                tool_messages.append(ToolMessage(
                    content=f"工具{tool_call['name']}不存在",
                    tool_call_id=tool_call["id"]
                ))
                continue

            # 执行工具调用
            try:
                tool_result = tool_func.invoke(tool_call["args"])
            except Exception as e:
                tool_result = f"工具调用失败：{str(e)}"

            # 根据工具类型处理结果
            if tool_call["name"] == "WriteToScratchpad":
                new_scratchpad = tool_result  # 更新草稿本为写入的笔记
                tool_messages.append(ToolMessage(
                    content=f"成功写入草稿本：{tool_result}",
                    tool_call_id=tool_call["id"]
                ))
            elif tool_call["name"] == "ReadFromScratchpad":
                tool_messages.append(ToolMessage(
                    content=f"草稿本内容：{state.scratchpad}\n读取理由：{tool_result}",
                    tool_call_id=tool_call["id"]
                ))
            elif tool_call["name"] == "search_web4query":
                tool_messages.append(ToolMessage(
                    content=f"搜索结果：{tool_result}",
                    tool_call_id=tool_call["id"]
                ))

    # 返回更新后的状态（messages追加工具调用结果，scratchpad可能更新）
    return {
        "messages": tool_messages,
        "scratchpad": new_scratchpad
    }


# --------------------------
# 7. 修复：终止条件判断（属性访问state）
# --------------------------
def should_continue(state: ScratchpadState) -> str:
    """判断是否继续：有工具调用则执行工具节点，否则结束"""
    last_message = state.messages[-1]
    return "tool_node" if (hasattr(last_message, "tool_calls") and last_message.tool_calls) else END


# --------------------------
# 8. 构建LangGraph & 运行
# --------------------------
# 初始化状态图
agent_builder = StateGraph(ScratchpadState)

# 添加节点
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)

# 添加边
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges("llm_call", should_continue, {"tool_node": "tool_node", END: END})
agent_builder.add_edge("tool_node", "llm_call")  # 工具调用后回到LLM节点

# 编译Agent
agent = agent_builder.compile()

# --------------------------
# 9. 修复：调用Agent（补充scratchpad字段）
# --------------------------
if __name__ == "__main__":
    query = "比较一下天空和海洋的颜色，虽然都是蓝色，有什么不同。"
    # 关键修复：传入scratchpad默认值（空字符串），匹配ScratchpadState结构
    input_state = {
        "scratchpad": "",  # 必传字段，设为空字符串
        "messages": [HumanMessage(content=query)]
    }

    # 运行Agent
    reply = agent.invoke(input_state)

    # 打印结果
    print("=== 最终Agent响应 ===")
    print(f"草稿本内容：{reply['scratchpad']}")
    print(f"最终消息：{reply['messages'][-1].content}")