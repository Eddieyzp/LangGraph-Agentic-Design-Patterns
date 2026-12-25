from langchain_core.prompts import PromptTemplate

# 重规划节点提示词模板：显性化协作上下文与流转逻辑
replan_template = """
角色：成长规划重规划师
任务：基于前序执行结果，调整剩余规划步骤

【协作上下文】
1. 前序执行节点成果：{executor_result}
2. 未满足的转化条件：{unfinished_conditions}
3. 关联逻辑：若前序步骤已满足某条件，删除对应待执行步骤

【原始规划框架】
- 初始步骤：{original_plan}
- 成长状态空间：{growth_state}

请输出调整后的Plan模型JSON，确保步骤与剩余转化条件一一对应
"""
replan_prompt = PromptTemplate.from_template(replan_template)

# 模拟流转时的变量填充：前序执行节点的结果被显性传入
global_state = {
    "executor_result": "【步骤2执行结果】已搜索到3门适配10岁孩子的线稿课程，分别是...",
    "unfinished_conditions": ["完成基础线稿兴趣班学习", "通过市级动漫比赛初选"],
    "original_plan": "1. 量化当前状态 2. 搜索线稿课程 3. 筛选适配课程 4. 报名学习",
    "growth_state": '{"current_state":{"绘画技能":"基础涂鸦"},"target_states":["掌握基础线稿"]}'
}
# 填充模板，生成完整提示词
filled_prompt = replan_prompt.format(**global_state)

# 打印填充后的完整提示词
print("填充后的重规划节点提示词：")
print("=" * 80)
print(filled_prompt)