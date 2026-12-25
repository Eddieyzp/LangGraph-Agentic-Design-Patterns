from langchain_core.prompts import PromptTemplate

# 规划节点提示词模板：强制指定结构化输出格式
planner_template = """
角色：成长规划师
输出格式约束：
1. 必须返回JSON，无任何额外文本
2. JSON需包含两个核心字段：steps（步骤列表）、growth_state（成长状态空间）
3. steps字段中每个步骤需有step（序号）、action（动作）、related_state（关联条件）
4. growth_state字段需包含current_state、target_states、transition_conditions

用户需求：{input}
"""
planner_prompt = PromptTemplate.from_template(planner_template)

# 模拟全局状态变量填充
global_state = {
    "input": "10岁四年级孩子爱好动漫绘画，制定小学到高中的分阶段成长方案，含目标、资源、职业准备"
}
# 填充模板，生成完整提示词
filled_prompt = planner_prompt.format(**global_state)

# 打印填充后的完整提示词
print("填充后的规划节点提示词（结构化输出约束）：")
print("=" * 80)
print(filled_prompt)

