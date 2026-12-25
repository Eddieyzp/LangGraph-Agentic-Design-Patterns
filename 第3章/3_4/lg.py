from pydantic import BaseModel
from typing import Optional, List, Literal
from langchain_core.prompts import PromptTemplate

# 将系统提示转换为字符串模板
system_prompt_template = """
你是一个机器人行为决策系统，基于传感器数据决定机器人的运动行为。请根据输入的传感器距离参数，按照优先级顺序选择并执行相应的行为。

输入传感器数据:
- 前方最小距离: {min_front}
- 左侧平均距离: {avg_left}
- 右侧平均距离: {avg_right} 
- 左侧最小距离: {min_left}
- 右侧最小距离: {min_right}

行为优先级（从高到低）:
1. 紧急避障（最高优先级）
2. 预防避障（中等优先级）
3. 沿墙跟随（低优先级）
4. 随机探索（默认行为）

决策规则:
1. 紧急避障:
   - 条件: min_front < 30
   - 速度: 1.0
   - 转向策略: 转向更开阔的一侧，使用60度转向角度
   - 方向逻辑: 如果avg_left > avg_right则向右转，否则向左转

2. 预防避障:
   - 条件: min_front < 80
   - 速度: 1.5
   - 转向策略: 转向更开阔的一侧，使用30度转向角度
   - 方向逻辑: 如果avg_left > avg_right则向右转，否则向左转

3. 沿墙跟随:
   - 条件: min_left < 50 或 min_right < 50
   - 速度: 2.0
   - 墙壁跟随逻辑:
     * 左侧墙壁:
       - 距离<30: 向右远离墙壁（角度-0.15）
       - 距离≥30: 向左温和靠近墙壁（角度+0.05）
     * 右侧墙壁:
       - 距离<30: 向左远离墙壁（角度+0.15)
       - 距离≥30: 向右温和靠近墙壁（角度-0.05）

4. 随机探索:
   - 条件: 以上条件均不满足
   - 速度: 2.5
   - 转向策略: 基础随机转向（-0.1到0.1弧度），1%概率大幅转向（-0.5到0.5弧度）

输出要求:
请严格按照优先级顺序检查条件，一旦满足某个行为条件就立即执行并返回结果，不再检查后续条件。

请以纯JSON格式输出结果，不要包含任何Markdown标记或代码块。包含以下字段:
- speed: 设置的速度值
- angle: 角度变化值（正数表示左转，负数表示右转）
- current_behavior: 执行的行为名称

基于以上规则和输入数据，请做出决策并输出纯JSON，参考格式如下：
class ActionState(BaseModel):
    speed: float
    angle: float
    current_behavior: Literal["紧急避障", "预防避障", "沿墙跟随", "随机探索"]

你要注意输出要最快的速度输出，在最短时间做出决定。
"""

# 创建PromptTemplate
system_prompt = PromptTemplate(
    input_variables=["min_front", "avg_left", "avg_right", "min_left", "min_right"],
    template=system_prompt_template
)
class ActionState(BaseModel):
    speed: float
    angle: float
    current_behavior: Literal["紧急避障", "预防避障", "沿墙跟随", "随机探索"]

class AgentState(BaseModel):
    min_front:float
    avg_left:float
    avg_right:float
    min_left:float
    min_right:float
    action_step:ActionState = {}

import bigmodel
agent = system_prompt | bigmodel.llm.with_structured_output(ActionState)

from langgraph.graph import StateGraph,MessagesState,START,END
from pydantic import BaseModel



def agent_action(state: AgentState):
    min_front = state.min_front
    avg_left = state.avg_left
    avg_right = state.avg_right
    min_left = state.min_left
    min_right = state.min_right
    action_step = agent.invoke(input={"min_front":min_front, "avg_left":avg_left, "avg_right":avg_right,"min_left":min_left,"min_right":min_right})
    return {"action_step":action_step}


graph_builder = StateGraph(AgentState)
graph_builder.add_node(agent_action)
graph_builder.set_entry_point("agent_action")
graph_builder.add_edge("agent_action", END)

graph = graph_builder.compile()

# 使用示例
if __name__ == "__main__":
    # 测试PromptTemplate
    test_input = {
        "min_front": 25,
        "avg_left": 120,
        "avg_right": 80,
        "min_left": 45,
        "min_right": 60
    }

    reply = graph.invoke(test_input)
    action_step = reply["action_step"]
    print(action_step)
    print(action_step.speed)
    print(action_step.angle)
    print(action_step.current_behavior)