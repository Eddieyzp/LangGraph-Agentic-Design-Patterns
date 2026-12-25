
from langgraph.graph import add_messages
from pydantic import BaseModel
from typing import Annotated,List
class AgentState(BaseModel):
    node_state:Annotated[List,add_messages]

class ReturnNodeValue:
    def __init__(self, node_secret: str):
        self._value = node_secret

    def __call__(self, state: AgentState):
        print(f"Adding {self._value} to {state.node_state}")
        return {"node_state": self._value}

from langgraph.graph import StateGraph,START,END
graph_builder = StateGraph(AgentState)
graph_builder.add_node("a", ReturnNodeValue("I'm A"))
graph_builder.add_node("b", ReturnNodeValue("I'm B"))
graph_builder.add_node("c", ReturnNodeValue("I'm C"))
graph_builder.add_node("d", ReturnNodeValue("I'm D"))

# 并行流程：a 输出到 b 和 c，然后输入到 d
graph_builder.add_edge(START, "a")
graph_builder.add_edge("a", "b")  # a → b
graph_builder.add_edge("a", "c")  # a → c（并行）
graph_builder.add_edge("b", "d")  # b → d
graph_builder.add_edge("c", "d")  # c → d
graph_builder.add_edge("d", END)

graph = graph_builder.compile()

if __name__ == '__main__':
    replys = graph.stream(input={"node_state":""})
    for reply in replys:
        print("---------")

