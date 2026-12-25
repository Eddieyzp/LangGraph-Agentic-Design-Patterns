from pydantic import BaseModel
from typing import Literal
from langgraph.graph import StateGraph, END

# 1. 极简状态与动作模型
class SimpleAction(BaseModel):
    """智能体动作：仅保留核心参数"""
    move: float  # 移动速度（0-3，0为停止）
    turn: float  # 转向（-1左转，1右转，0直行）
    behavior: Literal["避障", "回充", "漫游"]  # 仅3种核心行为

class SimpleState(BaseModel):
    """智能体状态：仅保留关键传感器数据"""
    obs_dist: float  # 障碍物距离（米）
    battery: float  # 电量（0-100）
    action: SimpleAction = None  # 输出动作


# 2. 简化决策逻辑（用硬编码代替大模型，更直观）
def decide(state: SimpleState) -> dict:
    """决策函数：按优先级返回动作"""
    # 最高优先级：避障（距离<2米）
    if state.obs_dist < 2:
        return {
            "action": SimpleAction(move=0.5, turn=1, behavior="避障")  # 减速右转
        }
    # 次优先级：回充（电量<20%）
    elif state.battery < 20:
        return {
            "action": SimpleAction(move=2, turn=0, behavior="回充")  # 直行回充
        }
    # 默认行为：漫游
    else:
        return {
            "action": SimpleAction(move=1.5, turn=0, behavior="漫游")  # 正常漫游
        }


# 3. 构建最简单的Langgraph图
graph_builder = StateGraph(SimpleState)
graph_builder.add_node("decide", decide)  # 唯一决策节点
graph_builder.set_entry_point("decide")  # 入口即决策
graph_builder.add_edge("decide", END)  # 一次决策完成

# 编译图
simple_graph = graph_builder.compile()

# 4. 测试（3种核心场景）
if __name__ == "__main__":
    test_scenes = [
        {"obs_dist": 1.5, "battery": 80},  # 有障碍→避障
        {"obs_dist": 5, "battery": 15},  # 低电量→回充
        {"obs_dist": 5, "battery": 60}  # 正常→漫游
    ]

    for i, scene in enumerate(test_scenes, 1):
        print(f"场景{i}数据：{scene}")
        res = simple_graph.invoke(scene)
        print(f"动作：{res['action'].dict()}\n")