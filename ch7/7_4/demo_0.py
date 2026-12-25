import json
import re
from typing import List, Tuple, Annotated, Literal, Optional, Dict, Any
from pydantic import BaseModel, Field, ValidationError
from langgraph.graph import StateGraph, END
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.checkpoint.memory import InMemorySaver

import bigmodel


# 模拟工具模块（避免依赖缺失）
class MockSearchTool:
    name = "search_web4query"

    @staticmethod
    def invoke(args: Dict[str, str]) -> str:
        return f"搜索结果：{args.get('query', '')} - 推荐10岁孩子动漫绘画入门课程"


executor_tools = [MockSearchTool()]


# --------------------------- 数据模型定义 ---------------------------
class GrowthState(BaseModel):
    """成长状态空间模型"""
    current_state: Dict[str, str] = Field(
        default_factory=dict,
        description="孩子当前状态",
        example={"绘画技能": "基础涂鸦阶段", "已学资源": "无系统课程", "年龄": "10岁（四年级）"}
    )
    target_states: List[Dict[str, str]] = Field(
        default_factory=list,
        description="分阶段目标状态",
        example=[
            {"阶段": "短期（1年内）", "绘画技能": "掌握基础线稿", "成果": "完成10幅线稿作品"}
        ]
    )
    transition_conditions: List[str] = Field(
        default_factory=list,
        description="状态间转化条件",
        example=["完成基础线稿兴趣班学习"]
    )


class Step(BaseModel):
    """单个成长规划步骤（增加可哈希支持）"""
    step: int = Field(description="步骤序号", example=1)
    action: str = Field(description="具体执行动作", example="搜索10岁孩子动漫绘画课程")
    related_state: str = Field(description="关联的状态转化条件", example="完成基础线稿兴趣班学习")

    # 实现哈希方法，让Step对象可哈希
    def __hash__(self):
        return hash((self.step, self.action, self.related_state))

    # 实现相等判断方法（配合哈希）
    def __eq__(self, other):
        if not isinstance(other, Step):
            return False
        return (self.step == other.step and
                self.action == other.action and
                self.related_state == other.related_state)


class Plan(BaseModel):
    """成长规划完整步骤"""
    steps: List[Step] = Field(default_factory=list, description="成长规划步骤列表")
    growth_state: GrowthState = Field(default_factory=GrowthState, description="成长状态空间")


# --------------------------- 自定义状态累加函数（替代add_messages） ---------------------------
def add_past_steps(
        existing: List[Tuple[Step, str]],
        new: List[Tuple[Step, str]]
) -> List[Tuple[Step, str]]:
    """自定义累加已执行步骤，避免add_messages算子的类型问题"""
    if not new:
        return existing or []
    return (existing or []) + new


class PlanExecute(BaseModel):
    """LangGraph共享状态结构"""
    input: str
    plan: List[Step] = Field(default_factory=list)
    growth_state: GrowthState = Field(default_factory=GrowthState)
    # 使用自定义累加函数，替代add_messages
    past_steps: Annotated[List[Tuple[Step, str]], add_past_steps] = Field(default_factory=list)
    response: str = Field(default="")


# --------------------------- 工具函数 ---------------------------
def extract_json_from_response(response_text: Any) -> dict:
    """从模型响应中提取JSON（兼容StringPromptValue和字符串）"""
    # 处理StringPromptValue类型，转为纯字符串
    if hasattr(response_text, 'text'):
        response_text = response_text.text

    # 确保是字符串类型
    if not isinstance(response_text, str):
        response_text = str(response_text)

    try:
        # 尝试直接解析
        return json.loads(response_text)
    except json.JSONDecodeError:
        # 提取JSON片段
        match = re.search(r'\{[\s\S]*\}', response_text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except:
                pass

        # 清理markdown代码块
        cleaned = response_text.strip()
        if cleaned.startswith('```json'):
            cleaned = cleaned[7:]
        if cleaned.startswith('```'):
            cleaned = cleaned[3:]
        if cleaned.endswith('```'):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except:
            # 返回默认结构
            return {
                "steps": [
                    {
                        "step": 1,
                        "action": "分析孩子当前状态并制定基础学习计划",
                        "related_state": "明确当前状态"
                    }
                ],
                "growth_state": {
                    "current_state": {"状态": "待评估"},
                    "target_states": [{"阶段": "短期", "目标": "开始学习"}],
                    "transition_conditions": ["开始基础学习"]
                }
            }


# --------------------------- 节点函数 ---------------------------
def plan_step(state: PlanExecute):
    """生成初始成长规划"""
    try:
        # 简化提示词，减少模型输出长度
        simple_prompt = PromptTemplate.from_template("""
        根据用户需求生成成长规划，输出简洁的JSON格式：
        {input}

        输出格式（必须严格遵循，仅返回JSON，无其他内容）：
        {{
          "steps": [
            {{"step": 1, "action": "评估10岁孩子动漫绘画基础水平", "related_state": "明确当前状态"}},
            {{"step": 2, "action": "搜索10岁孩子动漫线稿入门课程", "related_state": "完成基础线稿兴趣班学习"}},
            {{"step": 3, "action": "制定每周绘画练习计划", "related_state": "掌握基础线稿"}}
          ],
          "growth_state": {{
            "current_state": {{"绘画技能": "基础涂鸦阶段", "年龄": "10岁（四年级）"}},
            "target_states": [{{"阶段": "短期（1年内）", "绘画技能": "掌握基础线稿"}}],
            "transition_conditions": ["完成基础线稿兴趣班学习"]
          }}
        }}
        """.strip())

        # 确保获取纯字符串响应
        prompt_text = simple_prompt.format(input=state.input)
        llm_response = bigmodel.llm.invoke(prompt_text)

        # 兼容不同LLM返回格式
        response_text = llm_response.content if hasattr(llm_response, 'content') else str(llm_response)

        # 提取JSON
        plan_data = extract_json_from_response(response_text)

        # 验证并创建Plan对象
        plan_result = Plan(**plan_data)

        return {
            "plan": plan_result.steps,
            "growth_state": plan_result.growth_state
        }

    except Exception as e:
        print(f"plan_step错误: {e}")
        # 返回默认计划
        default_plan = Plan(
            steps=[
                Step(step=1, action="评估孩子当前动漫绘画水平", related_state="明确当前状态"),
                Step(step=2, action="搜索10岁孩子动漫线稿入门课程", related_state="完成基础线稿兴趣班学习"),
                Step(step=3, action="制定每周绘画练习计划", related_state="掌握基础线稿")
            ],
            growth_state=GrowthState(
                current_state={"绘画技能": "基础涂鸦阶段", "年龄": "10岁（四年级）"},
                target_states=[{"阶段": "短期（1年内）", "绘画技能": "掌握基础线稿"}],
                transition_conditions=["完成基础线稿兴趣班学习"]
            )
        )
        return {
            "plan": default_plan.steps,
            "growth_state": default_plan.growth_state
        }


def execute_step(state: PlanExecute) -> dict:
    """执行规划步骤"""
    if not state.plan:
        return {"past_steps": []}

    current_step = state.plan[0]

    # 执行逻辑（支持工具调用）
    if "搜索" in current_step.action:
        # 提取搜索关键词并调用工具
        search_query = re.sub(r'搜索|查询|查找', '', current_step.action).strip()
        tool_result = executor_tools[0].invoke({"query": search_query})
        result = f"【工具调用结果】{tool_result}"
    else:
        result = f"【步骤执行完成】{current_step.action}（推动状态转化：{current_step.related_state}）"

    return {"past_steps": [(current_step, result)]}


def replan_step(state: PlanExecute) -> dict:
    """重新规划（删除已执行步骤）"""
    remaining_steps = state.plan[1:] if len(state.plan) > 1 else []
    return {"plan": remaining_steps}


def should_end(state: PlanExecute) -> Literal["summary_node", "executor"]:
    """判断是否结束流程"""
    return "summary_node" if len(state.plan) == 0 else "executor"


def summary_step(state: PlanExecute) -> dict:
    """生成总结报告"""
    # 格式化已执行步骤
    executed_steps = "\n".join([
        f"{idx + 1}. {step.action} → {result}"
        for idx, (step, result) in enumerate(state.past_steps)
    ])

    summary = f"""
孩子动漫绘画成长规划报告
========================================

📋 原始需求：
{state.input}

📊 成长状态分析：
• 当前状态：{json.dumps(state.growth_state.current_state, ensure_ascii=False, indent=2)}
• 目标状态：{json.dumps(state.growth_state.target_states, ensure_ascii=False, indent=2)}
• 转化条件：{', '.join(state.growth_state.transition_conditions)}

✅ 已执行步骤：
{executed_steps}

💡 核心建议：
1. 优先选择适配10岁孩子认知水平的动漫线稿入门课程，避免难度过高
2. 每周安排2-3次绘画练习，每次30分钟左右，注重基础线条训练
3. 完成基础线稿学习后，可尝试参加市级青少年动漫绘画比赛
4. 长期可关注动漫专业特色高中的招生要求，提前规划学习路径
    """
    return {"response": summary}


# --------------------------- 构建并运行图 ---------------------------
# 构建状态图
graph_builder = StateGraph(PlanExecute)
graph_builder.add_node("plan_node", plan_step)
graph_builder.add_node("executor", execute_step)
graph_builder.add_node("replan_node", replan_step)
graph_builder.add_node("summary_node", summary_step)

# 设置节点关系
graph_builder.set_entry_point("plan_node")
graph_builder.add_edge("plan_node", "executor")
graph_builder.add_edge("executor", "replan_node")
graph_builder.add_conditional_edges(
    "replan_node",
    should_end,
    {"summary_node": "summary_node", "executor": "executor"}
)
graph_builder.add_edge("summary_node", END)

# 编译工作流（启用内存检查点）
memory = InMemorySaver()
graph = graph_builder.compile(checkpointer=memory)

# 测试运行
if __name__ == '__main__':
    config = {"configurable": {"thread_id": "child_growth_plan_001"}}

    # 测试任务
    simple_task = "10岁孩子喜欢动漫绘画，如何从基础开始学习？"

    print("开始生成孩子动漫绘画成长规划...\n")

    try:
        # 执行工作流
        result = graph.invoke({"input": simple_task}, config=config)

        # 输出结果
        print("=" * 60)
        print("孩子兴趣成长规划报告：")
        print("=" * 60)
        print(result["response"])

    except Exception as e:
        print(f"执行过程中出现错误: {e}")
        import traceback

        traceback.print_exc()