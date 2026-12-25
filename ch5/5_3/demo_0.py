from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import END, StateGraph,add_messages
from typing import Annotated, List, Dict, Any, TypedDict


from langchain.agents import create_agent
import bigmodel
agent = create_agent(
    model=bigmodel.llm
)

reply = agent.invoke({"messages":"你好"})
print(reply["messages"][-1].content)


