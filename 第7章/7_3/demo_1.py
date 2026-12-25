from typing import TypedDict, Optional
from pydantic import BaseModel, ValidationError
from langgraph.graph import StateGraph, END

# 定义强类型数据模型（核心：继承TypedDict的类型约束能力，新增运行时校验）
class GraphStateBaseModel(BaseModel):
    user_query: str          # 必选字段，字符串类型（与TypedDict共通）
    tool_result: Optional[str] = None  # 可选字段+默认值
    is_finished: bool = False

    # 自定义校验规则（BaseModel增强能力，TypedDict无）
    def validate_query_length(self):
        if len(self.user_query) > 100:
            raise ValueError("用户查询长度不能超过100字符")

# 定义Langgraph节点：遵循类型约束，且可触发运行时校验
def process_query_model(state: GraphStateBaseModel) -> GraphStateBaseModel:
    # 运行时校验（BaseModel增强能力，TypedDict无）
    state.validate_query_length()
    # 类型约束逻辑与TypedDict一致（核心共通点）
    state.tool_result = f"处理查询：{state.user_query}"
    state.is_finished = True
    return state

# 构建Langgraph流程（BaseModel同样适配StateGraph，与TypedDict共通）
graph_model = StateGraph(GraphStateBaseModel).add_node("process", process_query_model).set_entry_point("process").add_edge("process", END).compile()

# 运行流程：触发BaseModel的运行时类型校验
try:
    # 合法输入（类型约束符合要求）
    valid_input_model = {"user_query": "Langgraph使用教程"}
    result_model = graph_model.invoke(valid_input_model)
    print("BaseModel流程结果：", result_model)

    # 非法输入（长度超限，触发运行时校验错误）
    invalid_input_model = {"user_query": "a" * 100, "is_finished": False}
    graph_model.invoke(invalid_input_model)
except ValidationError as e:
    print("BaseModel运行时校验错误：", e.errors())