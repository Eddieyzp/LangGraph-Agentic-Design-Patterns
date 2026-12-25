from langchain_core.prompts import PromptTemplate

# 规划节点提示词模板：严格绑定全局状态中的input字段，明确状态抽象要求
planner_template = """
你是专业孩子兴趣成长规划师，核心职责：
1. 抽象成长状态空间（当前状态+分阶段目标+转化条件）
2. 拆解可落地步骤，每步关联转化条件
3. 步骤需标注是否调用搜索，搜索关键词需精准

用户需求：{input}
输出要求：仅返回符合Plan模型的JSON格式，无额外文本
"""
planner_prompt = PromptTemplate.from_template(planner_template)

# 模拟LangGraph节点执行：从全局状态提取input变量填充模板
global_state = {
    "input": "10岁四年级孩子爱好动漫绘画，制定小学到高中的分阶段成长方案，含目标、资源、职业准备"
}
# 填充后的提示词自动承接全局状态信息，确保规划逻辑锚定用户真实需求
filled_prompt = planner_prompt.format(**global_state)
# 打印填充后的完整提示词
print("填充后的规划节点提示词：")
print("=" * 80)
print(filled_prompt)