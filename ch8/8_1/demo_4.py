from langchain_core.prompts import PromptTemplate

# 执行节点提示词：明确“仅落地步骤，不调整规划”的职责
executor_template = """
角色：成长规划执行助手
核心任务：仅执行指定步骤，不修改规划目标
职责红线：1. 不新增/删除步骤 2. 不调整状态转化条件 3. 需调用工具时仅用search_web4query

状态信息：
- 当前状态：{current_state}
- 待执行步骤：{current_step}
- 关联条件：{related_state}

请执行该步骤，返回具体结果（无需格式封装）
"""
executor_prompt = PromptTemplate.from_template(executor_template)

# 重规划节点提示词：明确“仅调整步骤，不执行任务”的职责
replan_template = """
角色：成长规划重规划师
核心任务：基于执行结果调整剩余步骤，不落地具体动作
职责红线：1. 不执行搜索/操作类任务 2. 调整后步骤需关联原状态转化条件

状态信息：
- 已执行步骤：{past_steps_str}
- 剩余转化条件：{unfinished_conditions}

请输出调整后的Plan模型JSON，仅保留未执行步骤
"""
replan_prompt = PromptTemplate.from_template(replan_template)

# 模拟执行节点变量填充
executor_global_state = {
    "current_state": {"绘画技能": "基础涂鸦阶段", "年龄": "10岁（四年级）"},
    "current_step": "调用TavilySearch搜索：10岁孩子动漫线稿入门课程",
    "related_state": "完成基础线稿兴趣班学习"
}
executor_filled_prompt = executor_prompt.format(**executor_global_state)

# 打印执行节点填充后的提示词
print("\n填充后的执行节点提示词：")
print("=" * 80)
print(executor_filled_prompt)