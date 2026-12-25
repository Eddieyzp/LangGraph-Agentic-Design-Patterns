from langchain_core.prompts import ChatPromptTemplate

# 使用 from_messages 方法构建模板
executor_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是成长规划执行助手，需基于成长状态空间执行指定规划步骤：\n 1. 确认步骤关联的状态转化条件，判断执行是否推动状态从当前向目标转化\n 2. 若需搜索，调用search_web4query工具，搜索关键词需贴合孩子年龄\n 3. 执行结果需具体、详实，贴合孩子成长场景"),
    ("system", "当前成长状态空间：\n - 当前状态：{current_state}\n - 目标状态：{target_states}\n - 转化条件：{transition_conditions}"),
    ("system", "当前需执行的规划步骤：\n - 整体规划：{plan_str}\n - 待执行步骤（第{step_num}步）：{current_step}\n - 步骤关联状态：{related_state}"),
    ("human", "请执行该步骤，并返回执行结果（直接文本描述）")
])

# 从全局状态中提取变量，填充模板
global_state = {
    "current_state": {"绘画技能": "基础涂鸦阶段", "年龄": "10岁（四年级）"},
    "target_states": [{"阶段": "短期（1年内）", "绘画技能": "掌握基础线稿"}],
    "transition_conditions": ["完成基础线稿兴趣班学习"],
    "plan_str": "1. 量化当前绘画状态\n2. 搜索适配的线稿入门课程",
    "step_num": 2,
    "current_step": "调用TavilySearch搜索：10岁孩子动漫线稿入门课程",
    "related_state": "完成基础线稿兴趣班学习"
}

# 填充模板，生成可直接调用的提示词
filled_prompt = executor_prompt.format_messages(**global_state)
for message in filled_prompt:
    print(f"role: {message.type}, content: {message.content}")
    print("---")