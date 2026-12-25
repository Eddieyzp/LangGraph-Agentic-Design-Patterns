from langgraph.graph import StateGraph, END


# ------------------------------
# 模拟虚拟工具类实现（保持不变）
# ------------------------------
class DemandParser:
    """需求解析工具：提取关键信息"""

    def __init__(self, task: str):
        self.info = self._parse(task)

    def _parse(self, task: str) -> dict:
        return {
            "people": "60岁老人+5岁小孩+成人",
            "budget": 2000,
            "days": 2,
            "requirements": "不要太拥挤",
            "type": "家庭友好型"
        }

    def __call__(self) -> dict:
        return self.info


class TravelDBTool:
    """旅游数据库工具：筛选目的地"""

    @staticmethod
    def query(people: str, budget: int, days: int, type: str) -> list:
        return [
            {
                "city": "苏州",
                "reason": "园林景观优美，人流量适中，适合老人小孩慢行",
                "distance": "短途（2小时车程内）",
                "estimated_cost": 1800
            },
            {
                "city": "无锡",
                "reason": "太湖风光秀丽，景点分散不拥挤，有适合儿童的乐园",
                "distance": "短途（1.5小时车程内）",
                "estimated_cost": 1600
            },
            {
                "city": "常州",
                "reason": "恐龙园适合儿童，但周末可能略拥挤",
                "distance": "短途（1.5小时车程内）",
                "estimated_cost": 1700
            }
        ]


class TrafficTool:
    """交通查询工具：查询往返交通"""

    @staticmethod
    def query(from_city: str, to_city: str, date: str) -> dict:
        return {
            "go": {
                "type": "高铁",
                "time": "周六 08:30-10:00",
                "price": 60 * 3,  # 3人总价
                "note": "车站有无障碍通道，适合老人"
            },
            "return": {
                "type": "高铁",
                "time": "周日 16:30-18:00",
                "price": 60 * 3,
                "note": "返程时间宽松，避免疲劳"
            }
        }


class HotelTool:
    """住宿查询工具：查询酒店信息"""

    @staticmethod
    def query(city: str, budget: float, feature: str) -> dict:
        return {
            "name": f"{city}园林酒店",
            "price": budget,
            "address": "市中心，步行5分钟到景点",
            "feature": "有电梯、儿童设施、早餐自助",
            "note": "提前预订可享受家庭房折扣"
        }


class SpotTool:
    """景点推荐工具：推荐适合的景点"""

    @staticmethod
    def recommend(city: str, people: str) -> list:
        spots = {
            "苏州": [
                {"name": "拙政园", "note": "提前预约，错峰游览，人少景美"},
                {"name": "平江路", "note": "步行街，适合慢走，有特色小吃"},
                {"name": "苏州博物馆", "note": "免费开放，空调舒适，适合老人休息"}
            ],
            "无锡": [
                {"name": "鼋头渚", "note": "环湖步道平缓，适合推婴儿车"},
                {"name": "蠡园", "note": "人少清净，荷花池景观优美"},
                {"name": "无锡动物园", "note": "儿童喜爱，动物种类丰富"}
            ],
            "常州": [
                {"name": "中华恐龙园", "note": "儿童乐园，项目丰富"},
                {"name": "淹城春秋乐园", "note": "文化景点，人相对较少"}
            ]
        }
        return spots[city]


class ItineraryBuilder:
    """行程编排工具：整合各类信息"""

    @staticmethod
    def combine(traffic: dict, hotel: dict, spots: list) -> dict:
        return {
            "traffic": traffic,
            "hotel": hotel,
            "daily_plan": [
                {
                    "day": "周六（第一天）",
                    "morning": f"乘坐{traffic['go']['type']}前往{hotel['address'].split('，')[0]}，办理入住后休息",
                    "afternoon": f"游览{spots[0]['name']} - {spots[0]['note']}",
                    "evening": "酒店附近晚餐，早点休息"
                },
                {
                    "day": "周日（第二天）",
                    "morning": f"游览{spots[1]['name']} - {spots[1]['note']}",
                    "afternoon": f"游览{spots[2]['name']} - {spots[2]['note']}，之后前往车站返程",
                    "evening": "抵达家中，行程结束"
                }
            ]
        }


class ReportTool:
    """报告生成工具：生成可视化行程单"""

    @staticmethod
    def generate(itinerary: dict, budget_detail: int) -> str:
        traffic_cost = itinerary["traffic"]["go"]["price"] + itinerary["traffic"]["return"]["price"]
        hotel_cost = itinerary["hotel"]["price"]
        food_cost = budget_detail - traffic_cost - hotel_cost
        total_cost = budget_detail

        report = f"""
=======================================
🏕️  家庭短途游行程单（2天1晚）
=======================================
📋 核心信息
- 出行人员：{DemandParser("")._parse("")["people"]}
- 预算总额：{budget_detail}元
- 目的地：{itinerary["hotel"]["address"].split('，')[0]}
- 出行时间：周末

🚗 交通安排
▶ 去程：{itinerary["traffic"]["go"]["type"]} {itinerary["traffic"]["go"]["time"]}
  费用：{itinerary["traffic"]["go"]["price"]}元
  备注：{itinerary["traffic"]["go"]["note"]}
▶ 返程：{itinerary["traffic"]["return"]["type"]} {itinerary["traffic"]["return"]["time"]}
  费用：{itinerary["traffic"]["return"]["price"]}元
  备注：{itinerary["traffic"]["return"]["note"]}

🏨 住宿安排
- 酒店名称：{itinerary["hotel"]["name"]}
- 酒店地址：{itinerary["hotel"]["address"]}
- 酒店特色：{itinerary["hotel"]["feature"]}
- 费用：{itinerary["hotel"]["price"]}元
- 备注：{itinerary["hotel"]["note"]}

🗓️  每日行程
"""
        for day_plan in itinerary["daily_plan"]:
            report += f"""
{day_plan["day"]}
  🌅 上午：{day_plan["morning"]}
  🌞 下午：{day_plan["afternoon"]}
  🌙 晚上：{day_plan["evening"]}
"""

        report += f"""
💰 预算明细
- 交通费用：{traffic_cost}元（{traffic_cost / total_cost * 100:.1f}%）
- 住宿费用：{hotel_cost}元（{hotel_cost / total_cost * 100:.1f}%）
- 餐饮及其他：{food_cost}元（{food_cost / total_cost * 100:.1f}%）
- 总计：{total_cost}元（未超预算）

⚠️  温馨提示
1. 提前1天预约景点门票，避免现场排队
2. 携带老人常用药品和儿童必需品
3. 行程节奏较慢，预留充足休息时间
4. 选择清淡饮食，适合老人和儿童肠胃

=======================================
✅ 行程规划完成！祝您旅途愉快！
=======================================
        """
        return report


# ------------------------------
# 核心节点函数（修改为字典格式状态）
# ------------------------------
# 1. 需求解析（理解家庭情况、预算、偏好）
def parse_travel_demand(state: dict) -> dict:
    # 调用需求解析模块，提取关键信息
    demand_parser = DemandParser(state["task"])
    state["tool_results"]["demand"] = demand_parser()
    state["progress"] = "已解析需求"
    return state


# 2. 目的地筛选（调用本地旅游数据库工具）
def select_destination(state: dict) -> dict:
    demand = state["tool_results"]["demand"]
    # 调用旅游数据查询工具，筛选符合条件的目的地
    dest_options = TravelDBTool.query(
        people=demand["people"],
        budget=demand["budget"],
        days=demand["days"],
        type=demand["type"]
    )
    state["tool_results"]["destinations"] = dest_options
    state["progress"] = "已选目的地"
    return state


# 3. 行程编排（整合交通、住宿、景点）
def arrange_itinerary(state: dict) -> dict:
    # 选取最优目的地（这里选第一个）
    dest = state["tool_results"]["destinations"][0]
    demand = state["tool_results"]["demand"]

    # 调用各类工具获取信息
    traffic_info = TrafficTool.query(
        from_city="当前城市",
        to_city=dest["city"],
        date="周末"
    )
    hotel_info = HotelTool.query(
        city=dest["city"],
        budget=demand["budget"] * 0.4,  # 住宿占40%预算
        feature="near-scenic-spot,elder-friendly"
    )
    spot_info = SpotTool.recommend(
        city=dest["city"],
        people=demand["people"]
    )

    # 整合生成行程
    itinerary = ItineraryBuilder.combine(traffic_info, hotel_info, spot_info)
    state["tool_results"]["itinerary"] = itinerary
    state["progress"] = "已订行程"
    return state


# 4. 结果输出（生成可视化行程单）
def generate_travel_report(state: dict) -> dict:
    report = ReportTool.generate(
        itinerary=state["tool_results"]["itinerary"],
        budget_detail=state["tool_results"]["demand"]["budget"]
    )
    state["result"] = report
    state["progress"] = "完成"
    return state


# ------------------------------
# 构建并运行工作流（使用字典状态）
# ------------------------------
# 构建智能体工作流图（无需指定类型，默认使用字典）
graph = StateGraph(dict)

# 添加节点
graph.add_node("parse_demand", parse_travel_demand)
graph.add_node("select_dest", select_destination)
graph.add_node("arrange_plan", arrange_itinerary)
graph.add_node("generate_report", generate_travel_report)

# 定义流程顺序：解析需求→选目的地→编行程→出报告→结束
graph.set_entry_point("parse_demand")
graph.add_edge("parse_demand", "select_dest")
graph.add_edge("select_dest", "arrange_plan")
graph.add_edge("arrange_plan", "generate_report")
graph.add_edge("generate_report", END)

# 编译并运行智能体（传入字典格式的初始状态）
travel_agent = graph.compile()
result = travel_agent.invoke({
    "task": "规划周末2天家庭短途游，带60岁老人和5岁小孩，预算2000元内，不要太拥挤",
    "progress": "待规划",
    "tool_results": {},
    "result": ""
})

# 输出最终行程单
print(result["result"])