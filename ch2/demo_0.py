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
    temperature=0.7  # 生成随机性（0-1，值越高回复越灵活）
)

# 单轮对话示例
print("===== 单轮对话 =====")
single_reply = llm.invoke("你好，请问你是什么模型？")
print(f"Qwen回复：{single_reply.content}")

# 多轮对话示例（携带历史上下文）
print("\n===== 多轮对话 =====")
# 构建对话历史（HumanMessage为用户消息，AIMessage为模型回复）
messages = [
    HumanMessage(content="你好，我叫小明"),
    AIMessage(content="你好小明！很高兴认识你，有什么可以帮你的吗？")
]
# 新增用户消息
messages.append(HumanMessage(content="还记得我叫什么吗？"))
# 调用模型（传入完整对话历史）
multi_reply = llm.invoke(messages)
print(f"Qwen回复：{multi_reply.content}")