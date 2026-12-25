from langgraph.graph import StateGraph,END
import bigmodel

from pydantic import BaseModel
class AgentState(BaseModel):
    message:str


def chatbot(state:AgentState):
    message=state.message

    llm = bigmodel.llm
    reply = llm.invoke(message).content
    return {"message":reply}


graph_builder = StateGraph(AgentState)
graph_builder.add_node(chatbot)
graph_builder.set_entry_point("chatbot")
graph_builder.add_edge("chatbot", END)
graph = graph_builder.compile()

if __name__ == '__main__':
    reply = graph.invoke({"message":"你好"})
    print(reply)