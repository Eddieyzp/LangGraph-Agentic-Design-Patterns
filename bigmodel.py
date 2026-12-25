from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage, AIMessage  # 用于构建多轮对话消息

# 配置API密钥（替换为你的实际密钥）
api_key = "sk-17f687f6c5ac4647a9d9f649598a7cfe"  # 从阿里云灵积平台获取

# 选择Qwen3模型（可选：qwen3-7b、qwen3-72b、qwen3-max等，需对应权限）
choice_model = "qwen3-max"

# 初始化LLM实例（利用OpenAI兼容接口调用Qwen）
llm = ChatOpenAI(
    model_name=choice_model,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",  # Qwen兼容OpenAI的API地址
    api_key=api_key,
    temperature=0.29  # 生成随机性（0-1，值越高回复越灵活）
)

from langgraph.graph import add_messages
from typing import Annotated,List
from pydantic import BaseModel,Field
class BaseAgentState(BaseModel):
    messages:Annotated[List,add_messages] = Field(default=[],description="用于信息流转的内部存储状态空间")





