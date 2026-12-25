
import random
def random_response(message, history):
    return random.choice(["Yes", "No"])

from langchain_openai import ChatOpenAI
api_key="sk-17f687f6c5ac4647a9d9f649598a7cfe"   #请读者替换成自己的Qwen API KEY，这里读者做演示
choice_model = "qwen3-max"
llm = ChatOpenAI(
    model_name=choice_model,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=api_key,
)



from langgraph.graph import StateGraph,MessagesState,add_messages,START,END
from langchain.messages import AnyMessage
from pydantic import BaseModel,Field
from typing import List,Annotated
class BaseAgentState(BaseModel):
    messages:Annotated[List[AnyMessage],add_messages] = Field(default=[],description="用在Agent中跟踪状态流转的信息列表")

graph_builder = StateGraph(BaseAgentState)





import gradio as gr
gr.ChatInterface(
    fn=random_response,
    type="messages"
).launch()




