from typing import List, Annotated
from pydantic import BaseModel
import operator
from langgraph.graph import StateGraph, START, END

class AgentState(BaseModel):
    # 使用operator.add来合并列表
    node_states: Annotated[List[str], operator.add] = []

class ReturnNodeValue:
    def __init__(self, node_secret: str):
        self._value = node_secret

    def __call__(self, state: AgentState):
        print(f"Adding {self._value} to {state.node_states}")
        # 返回要添加到列表的值
        return {"node_states": [self._value]}

# 创建图
graph_builder = StateGraph(AgentState)
graph_builder.add_node("a", ReturnNodeValue("I'm A"))
graph_builder.add_node("b", ReturnNodeValue("I'm B"))
graph_builder.add_node("c", ReturnNodeValue("I'm C"))
graph_builder.add_node("d", ReturnNodeValue("I'm D"))

# 设置边
graph_builder.add_edge(START, "a")
graph_builder.add_edge("a", "b")
graph_builder.add_edge("a", "c")
graph_builder.add_edge("b", "d")
graph_builder.add_edge("c", "d")
graph_builder.add_edge("d", END)

graph = graph_builder.compile()

if __name__ == '__main__':
    replys = graph.stream(input={"node_states": []})
    for reply in replys:
        print(reply)
        print("---------")