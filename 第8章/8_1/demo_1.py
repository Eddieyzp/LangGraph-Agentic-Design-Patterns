from langchain_core.prompts import PromptTemplate

# 构建执行节点的提示词模板（单一字符串模板，适配PromptTemplate）
# 合并system/human消息为统一字符串，保留所有变量占位符
executor_template = """
你是成长规划执行助手，需基于成长状态空间执行指定规划步骤：
1. 确认步骤关联的状态转化条件，判断执行是否推动状态从当前向目标转化
2. 若需搜索，调用search_web4query工具，搜索关键词需贴合孩子年龄
3. 执行结果需具体、详实，贴合孩子成长场景

当前成长状态空间：
- 当前状态：{current_state}
- 目标状态：{target_states}
- 转化条件：{transition_conditions}

当前需执行的规划步骤：
- 整体规划：{plan_str}
- 待执行步骤（第{step_num}步）：{current_step}
- 步骤关联状态：{related_state}

请执行该步骤，并返回执行结果（直接文本描述）
"""

# 初始化PromptTemplate（指定模板和输入变量，可选但建议显式声明）
executor_prompt = PromptTemplate(
    template=executor_template,
    input_variables=["current_state", "target_states", "transition_conditions",
                     "plan_str", "step_num", "current_step", "related_state"]
)

# 从全局状态中提取变量（模拟LangGraph节点执行时的变量提取逻辑）
global_state = {
    "current_state": {"绘画技能": "基础涂鸦阶段", "年龄": "10岁（四年级）"},
    "target_states": [{"阶段": "短期（1年内）", "绘画技能": "掌握基础线稿"}],
    "transition_conditions": ["完成基础线稿兴趣班学习"],
    "plan_str": "1. 量化当前绘画状态\n2. 搜索适配的线稿入门课程",
    "step_num": 2,
    "current_step": "调用TavilySearch搜索：10岁孩子动漫线稿入门课程",
    "related_state": "完成基础线稿兴趣班学习"
}

# 填充模板（PromptTemplate使用format方法，而非format_messages）
filled_prompt = executor_prompt.format(**global_state)
# 打印填充后的完整提示词
print("填充后的提示词：")
print("=" * 80)
print(filled_prompt)