from langgraph.graph import  StateGraph,MessagesState,START,END,add_messages
import bigmodel

from langchain.tools import tool

# 定义工具
@tool
def search_tool(query: str) -> str:
    """搜索工具"""
    return f"搜索结果：{query}相关信息..."
@tool
def calculator_tool(expression: str) -> str:
    """计算器工具"""
    try:
        return str(eval(expression))
    except:
        return "计算错误"



