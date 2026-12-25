from typing import Annotated, List, Dict
from langgraph.graph.message import add_messages
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END


# 1. 定义对话状态（messages必须是字典列表）
class QwenState(BaseModel):
    messages: Annotated[List, add_messages]

# 2. 配置Qwen3模型
api_key = "sk-17f687f6c5ac4647a9d9f649598a7cfe"  # 替换为你的密钥
choice_model = "qwen3-max"
# 初始化LLM实例（利用OpenAI兼容接口调用Qwen）
llm = ChatOpenAI(
    model_name=choice_model,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",  # Qwen兼容OpenAI的API地址
    api_key=api_key,
    temperature=0.7  # 生成随机性（0-1，值越高回复越灵活）
)

# 3. 生成回复的节点函数（修正格式转换）
def generate_reply(state: QwenState) -> QwenState:
    # 从状态中获取消息列表（字典格式）
    messages = state.messages  # 格式：[{"role": "user", "content": "..."}]

    # 调用模型（直接传入消息列表，无需外层包装）
    reply = llm.invoke(messages)  # reply是AIMessage对象

    # 返回更新后的状态（messages会自动追加）
    return {"messages": reply.content}


# 4. 构建对话图
graph_builder = StateGraph(QwenState)
graph_builder.add_node("generate", generate_reply)
graph_builder.add_edge(START, "generate")
graph_builder.add_edge("generate", END)
graph =  graph_builder.compile()


# 5. 测试运行（修正初始状态格式）
if __name__ == "__main__":

    # 测试1：单轮对话
    print("===== 单轮对话 =====")
    user_input1 = "你好，介绍一下langgraph的特点"

    result1 = graph.invoke(input={"messages":user_input1})
    print(f"用户：{user_input1}")
    print(f"Agent：{result1['messages'][-1].content}\n")  # 取最后一条回复

    # 测试2：多轮对话（基于历史）
    print("===== 多轮对话 =====")
    user_input2 = "刚才说的特点中，哪一点最关键？"
    initial_state2 = {
        "messages": [
            {"role": "user", "content": user_input1},
            {"role": "assistant", "content": result1["messages"][-1].content},
            {"role": "user", "content": user_input2}
        ]
    }
    result2 = graph.invoke(initial_state2)
    print(f"用户：{user_input2}")
    print(f"Agent：{result2['messages'][-1].content}")