
from pydantic import BaseModel

class AgentState(BaseModel):
    node_state:str

class ReturnNodeValue:
    def __init__(self, node_secret: str):
        self._value = node_secret

    def __call__(self, state: AgentState):
        print(f"Adding {self._value} to {state.node_state}")
        return {"node_state": self._value}

from langgraph.graph import StateGraph,MessagesState,START,END,add_messages
graph_builder = StateGraph(AgentState)
graph_builder.add_node("a", ReturnNodeValue("I'm A"))
graph_builder.add_node("b", ReturnNodeValue("I'm B"))
graph_builder.add_node("c", ReturnNodeValue("I'm C"))
graph_builder.add_node("d", ReturnNodeValue("I'm D"))

graph_builder.set_entry_point("a")
graph_builder.add_edge("a", "b")
graph_builder.add_edge("b", "c")
graph_builder.add_edge("c", "d")
graph_builder.add_edge("d", END)

graph = graph_builder.compile()

if __name__ == '__main__':
    replys = graph.stream(input={"node_state":""})
    for reply in replys:
        print(reply)
        print("----------------------")

