import re
import inspect
from langchain_core.prompts import PromptTemplate
from typing import List, Optional, Union, Callable, Any, Type, get_origin, get_args
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from pydantic.fields import FieldInfo


class ATOMPrompt:
    def __init__(self):
        # ATOM四要素初始化
        self.prompt_name: str = "atom_prompt_template"
        self.prompt_version: float = 1.0
        self.prompt_description: str = "基于ATOM方法论的Agent System Prompt设计模板"

        # ATOM核心模块
        self.agent_role = []  # A - 角色定位（谁做）
        self.task_description = []  # T - 任务说明（做什么）
        self.toolkit_definition = []  # T - 工具箱定义（用什么做）
        self.operating_logic = []  # O - 行动逻辑（怎么做）
        self.mission_constraints = []  # M - 任务约束（不能怎么做）

        # 补充信息（可选）
        self.context = []  # 背景上下文（补充信息）
        self._tool_note_marker = "可使用以下工具"  # 工具说明标记

        # 新增：是否启用了结构化输出（用于控制JSON包装）
        self._requires_json_output = False
    # ------------------------------ 基础链式添加方法 ------------------------------
    def step1_add_context(self, context: str = ""):
        """添加背景上下文（补充信息）"""
        if not context:
            raise ValueError("context是必填参数，不能为空")
        self.context.append(context)
        return self

    def step2_add_agent_role(self, identity: str, responsibilities: Optional[Union[str, List[str]]] = None,
                             communication_style: Optional[str] = None,
                             professional_traits: Optional[Union[str, List[str]]] = None,
                             mbti_type: Optional[str] = "ISTJ"):
        """添加角色定位（A - Agent Role），支持MBTI人格类型"""
        if not identity:
            raise ValueError("identity是必填参数，不能为空")

        mbti_info = self._get_mbti_personality(mbti_type)
        role_section = f"身份：{identity}"
        role_section += f"\nMBTI人格类型：{mbti_type}（{mbti_info['type_name']}）- {mbti_info['气质类型']}"
        role_section += f"\n人格特征：{mbti_info['核心特征']}"

        if communication_style is None:
            communication_style = mbti_info['沟通风格']
        if professional_traits is None:
            professional_traits = mbti_info['专业特质']
        elif isinstance(professional_traits, list):
            professional_traits = professional_traits + mbti_info['专业特质']

        if responsibilities:
            role_section += f"\n职责：{'；'.join(responsibilities)}" if isinstance(responsibilities,
                                                                                 list) else f"\n职责：{responsibilities}"
        if communication_style:
            role_section += f"\n沟通风格：{communication_style}"
        if professional_traits:
            role_section += f"\n专业特质：{'；'.join(professional_traits)}" if isinstance(professional_traits,
                                                                                        list) else f"\n专业特质：{professional_traits}"

        self.agent_role.append(role_section)
        self._update_role_with_tools()
        return self

    def step3_add_task_description(self, task_objective: str,
                                   scope: Optional[Union[str, List[str]]] = None,
                                   expected_outcome: Optional[Union[str, List[str]]] = None,
                                   time_requirement: Optional[str] = None,
                                   dependencies: Optional[Union[str, List[str]]] = None):
        """添加任务说明（T - Task Description）"""
        if not task_objective:
            raise ValueError("task_objective是必填参数，不能为空")

        task_section = f"核心目标：{task_objective}"
        if scope:
            task_section += f"\n任务范围：{'；'.join(scope)}" if isinstance(scope, list) else f"\n任务范围：{scope}"
        if expected_outcome:
            task_section += f"\n预期成果：{'；'.join(expected_outcome)}" if isinstance(expected_outcome,
                                                                                     list) else f"\n预期成果：{expected_outcome}"
        if time_requirement:
            task_section += f"\n时间要求：{time_requirement}"
        if dependencies:
            task_section += f"\n依赖资源：{'；'.join(dependencies)}" if isinstance(dependencies,
                                                                                 list) else f"\n依赖资源：{dependencies}"

        self.task_description.append(task_section)
        return self

    def step4_add_operating_logic(self, description: str, logic_type: Optional[str] = "任务逻辑",
                                  example: Optional[str] = None):
        """添加行动逻辑（O - Operating Logic）"""
        logic_section = f"【{logic_type}】{description}" + (f"\n示例：{example}" if example else "")
        self.operating_logic.append(logic_section)
        return self

    def step5_add_tools(self, tools: List[Union[BaseTool, Callable, str]],
                        trigger_scenarios: Optional[dict] = None,
                        limitations: Optional[dict] = None):
        """批量添加工具"""
        if trigger_scenarios is None:
            trigger_scenarios = {}
        if limitations is None:
            limitations = {}

        for tool in tools:
            tool_name = None
            if hasattr(tool, 'name'):
                tool_name = tool.name
            elif callable(tool):
                tool_name = tool.__name__
            elif isinstance(tool, str):
                tool_name = tool

            self.__add_toolkit_definition(
                tool=tool,
                tool_name=tool_name,
                trigger_scenario=trigger_scenarios.get(tool_name, f"当需要调用{tool_name}功能时"),
                limitations=limitations.get(tool_name)
            )

        self._update_role_with_tools()
        return self

    def step6_add_mission_constraints(self, description: str, constraint_type: str = "mission constraints"):
        """添加任务约束（M - Mission Constraints）"""
        if not constraint_type or not description:
            raise ValueError("constraint_type和description是必填参数，不能为空")
        self.mission_constraints.append(f"【{constraint_type}】{description}")
        return self

    # ------------------------------ 自动解析Pydantic结构（兼容V2） ------------------------------
    def step7_add_struct_definition(
            self,
            struct_classes: List[Type[BaseModel]],
            purpose: Optional[str] = "LLM输出必须严格匹配此结构，禁止添加额外字段或修改字段名"
    ) -> "ATOMPrompt":
        """自动解析Pydantic结构并标记需要JSON输出"""
        for cls in struct_classes:
            if not issubclass(cls, BaseModel):
                raise ValueError(f"传入的{cls.__name__}不是Pydantic BaseModel子类")

        # 解析逻辑不变...
        def _parse_model(cls: Type[BaseModel]) -> str:
            class_name = cls.__name__
            class_doc = cls.__doc__.strip() if cls.__doc__ else "无详细描述"

            field_info_list = []
            for field_name, field in cls.model_fields.items():
                field_type = self._get_field_type_from_fieldinfo(field)
                field_desc = field.description.strip() if field.description else "无描述"
                required = self._is_field_required(field)

                field_info = f"- {field_name}（类型：{field_type}，{required}）：{field_desc}"
                field_info_list.append(field_info)

            fields_str = "\n  ".join(field_info_list)
            return f"{class_name}（用途：{class_doc}）：\n  字段定义：\n  {fields_str}".strip()

        struct_desc_list = []
        processed_classes = []
        queue = list(struct_classes)
        while queue:
            cls = queue.pop(0)
            if cls in processed_classes:
                continue

            parsed_model = _parse_model(cls)
            struct_desc_list.append(parsed_model)
            processed_classes.append(cls)

            for field_name, field in cls.model_fields.items():
                nested_cls = self._get_nested_model_from_fieldinfo(field)
                if nested_cls and nested_cls not in processed_classes and nested_cls not in queue:
                    queue.append(nested_cls)

        unique_struct_desc = list(dict.fromkeys(struct_desc_list))
        struct_desc = "\n\n".join(unique_struct_desc)
        constraint_desc = f"{purpose}。具体结构定义如下：\n{struct_desc}\n\n输出要求：1. 严格匹配JSON结构；2. 禁止额外字段；3. 正确包含嵌套字段。"

        self.step6_add_mission_constraints(
            constraint_type="输出结构约束",
            description=constraint_desc
        )

        # ✅ 设置标志：启用结构化输出 → 要求JSON包装 FINAL_ANSWER
        self._requires_json_output = True

        return self

    def _get_field_type_from_fieldinfo(self, field: FieldInfo) -> str:
        """从FieldInfo对象获取字段类型（兼容Pydantic v2）"""
        # 优先使用annotation属性（Pydantic v2）
        if hasattr(field, 'annotation') and field.annotation is not None:
            return self._get_field_type_str(field.annotation)

        # 备选方案：尝试从其他属性获取类型信息
        if hasattr(field, 'type_') and field.type_ is not None:
            return self._get_field_type_str(field.type_)

        # 最后尝试从metadata获取
        if hasattr(field, 'metadata') and field.metadata:
            for meta in field.metadata:
                if hasattr(meta, 'type'):
                    return str(meta.type)

        return "any"

    def _is_field_required(self, field: FieldInfo) -> str:
        """判断字段是否必需（兼容Pydantic v2）"""
        # Pydantic v2 使用 is_required 方法
        if hasattr(field, 'is_required') and callable(field.is_required):
            return "必填" if field.is_required() else "可选"

        # Pydantic v1 或备选方案
        if hasattr(field, 'required'):
            return "必填" if field.required else "可选"

        # 默认处理
        return "必填"

    def _get_nested_model_from_fieldinfo(self, field: FieldInfo) -> Optional[Type[BaseModel]]:
        """从FieldInfo对象提取嵌套的自定义Model（兼容Pydantic v2）"""
        # 优先使用annotation属性（Pydantic v2）
        if hasattr(field, 'annotation') and field.annotation is not None:
            return self._get_nested_model(field.annotation)

        # 备选方案
        if hasattr(field, 'type_') and field.type_ is not None:
            return self._get_nested_model(field.type_)

        return None

    # ------------------------------ 辅助工具方法 ------------------------------
    def _update_role_with_tools(self):
        """更新角色描述中的工具权限"""
        if not self.toolkit_definition or not self.agent_role:
            return

        tool_names = []
        tool_name_pattern = re.compile(r"工具：(.+?)(\n|$)")
        for tool_section in self.toolkit_definition:
            match = tool_name_pattern.search(tool_section)
            if match:
                tool_names.append(match.group(1))

        if tool_names:
            tool_note = f"\n工具权限：{self._tool_note_marker}【{', '.join(tool_names)}】，具体功能参考「工具箱定义」。"
            updated_roles = [role + tool_note if self._tool_note_marker not in role else role for role in
                             self.agent_role]
            self.agent_role = updated_roles

    def __add_toolkit_definition(self, tool: Union[BaseTool, Callable, str] = None,
                                 tool_name: Optional[str] = None,
                                 functionality: Optional[str] = None,
                                 trigger_scenario: Optional[str] = None,
                                 limitations: Optional[str] = None,
                                 special_notes: Optional[str] = None):
        """添加单个工具定义"""
        if tool is not None:
            tool_info = self._extract_tool_info(tool)
            tool_name = tool_name or tool_info['name']
            functionality = functionality or tool_info['functionality']
            if not trigger_scenario:
                trigger_scenario = f"当需要{functionality}时使用此工具"

        if not tool_name or not functionality or not trigger_scenario:
            raise ValueError("tool_name、functionality和trigger_scenario为必填参数")

        tool_section = f"工具：{tool_name}\n功能：{functionality}\n触发场景：{trigger_scenario}"
        if limitations:
            tool_section += f"\n限制：{limitations}"
        if special_notes:
            tool_section += f"\n特殊说明：{special_notes}"

        self.toolkit_definition.append(tool_section)
        return self

    def _extract_tool_info(self, tool: Union[BaseTool, Callable, str]) -> dict:
        """提取工具信息"""
        tool_info = {'name': '', 'functionality': '', 'input_format': ''}
        if isinstance(tool, BaseTool):
            tool_info['name'] = tool.name
            tool_info['functionality'] = tool.description
            if hasattr(tool, 'args_schema') and tool.args_schema:
                try:
                    schema = tool.args_schema.model_json_schema()
                    if 'properties' in schema:
                        params = [f"{k}: {v.get('type', 'any')} ({v.get('description', '')})"
                                  for k, v in schema['properties'].items()]
                        tool_info['input_format'] = "; ".join(params)
                except Exception:
                    tool_info['input_format'] = self._extract_params_from_func(tool)
            else:
                tool_info['input_format'] = self._extract_params_from_func(tool)
        elif callable(tool):
            tool_info['name'] = tool.__name__
            tool_info['functionality'] = self._extract_functionality_from_docstring(tool.__doc__)
            tool_info['input_format'] = self._extract_params_from_func(tool)
        elif isinstance(tool, str):
            tool_info['name'] = tool
            tool_info['functionality'] = "功能描述待补充"
            tool_info['input_format'] = "参数格式待指定"
        return tool_info

    def _extract_params_from_func(self, func: Union[BaseTool, Callable]) -> str:
        """提取函数参数信息"""
        try:
            actual_func = func.func if isinstance(func, BaseTool) and hasattr(func, 'func') and callable(
                func.func) else func
            sig = inspect.signature(actual_func)
            params = []
            for param_name, param in sig.parameters.items():
                if param_name not in ['self', 'cls']:
                    param_type = self._get_type_name(param.annotation)
                    param_default = f" = {param.default}" if param.default != inspect.Parameter.empty else ""
                    params.append(f"{param_name}: {param_type}{param_default}")
            return "; ".join(params) if params else "无参数"
        except Exception:
            return "参数提取失败"

    def _extract_functionality_from_docstring(self, docstring: Optional[str]) -> str:
        """从文档字符串提取功能描述"""
        if not docstring:
            return "无功能描述"
        lines = docstring.strip().split('\n')
        functionality_lines = [line.strip() for line in lines if line.strip()
                               and not line.strip().startswith(('参数：', '返回值：', 'Args:', 'Returns:'))]
        return ' '.join(functionality_lines).strip() or "无功能描述"

    def _get_type_name(self, type_annotation) -> str:
        """获取类型注解名称"""
        if type_annotation == inspect.Parameter.empty:
            return "any"
        elif hasattr(type_annotation, '__name__'):
            return type_annotation.__name__
        elif hasattr(type_annotation, '_name'):
            return type_annotation._name
        else:
            return str(type_annotation)

    def _get_mbti_personality(self, mbti_type: str = "ISTJ") -> dict:
        """获取MBTI人格描述"""
        mbti_descriptions = {
            "ISTJ": {"type_name": "物流师", "气质类型": "守护者(SJ)", "核心特征": "严谨务实，注重细节和规则，责任感强",
                     "沟通风格": "直接、有条理、基于事实", "专业特质": ["高度责任感", "组织能力强", "注重细节"]},
            "ISFJ": {"type_name": "守护者", "气质类型": "守护者(SJ)", "核心特征": "细心体贴，忠诚可靠，注重和谐",
                     "沟通风格": "温和、体贴、注重他人感受", "专业特质": ["有同情心", "责任心强", "团队合作"]},
            "INTJ": {"type_name": "建筑师", "气质类型": "理性者(NT)", "核心特征": "战略思维，独立自主",
                     "沟通风格": "逻辑严谨、直接了当", "专业特质": ["战略思维", "独立性", "创新意识"]}
        }
        mbti_type = mbti_type.upper()
        if mbti_type not in mbti_descriptions:
            raise ValueError(f"无效的MBTI类型: {mbti_type}。支持的类型: {', '.join(mbti_descriptions.keys())}")
        return mbti_descriptions[mbti_type]

    # ------------------------------ 生成PromptTemplate ------------------------------
    def _build_template(self):
        """构建ATOM结构化System Prompt"""
        template_parts = [
            "# SYSTEM PROMPT - ATOM方法论构建",
            "<!-- 基于方法论的Agent系统提示词：角色→任务→工具→逻辑→约束 -->",
            ""
        ]

        if self.agent_role:
            template_parts.extend([
                "## 🎭 AGENT ROLE (角色定位)",
                "<!-- 定义Agent的身份、职责、沟通风格、专业特质及可用工具 -->"
            ])
            for idx, role in enumerate(self.agent_role, 1):
                if '\n' in role:
                    role_lines = role.split('\n')
                    template_parts.append(f"{idx}. {role_lines[0]}")
                    template_parts.extend([f"   {line}" for line in role_lines[1:]])
                else:
                    template_parts.append(f"{idx}. {role}")
            template_parts.append("")

        if self.task_description:
            template_parts.extend([
                "## 🎯 TASK DESCRIPTION (任务说明)",
                "<!-- 定义Agent需完成的核心任务、目标范围与预期成果 -->"
            ])
            for idx, task in enumerate(self.task_description, 1):
                if '\n' in task:
                    task_lines = task.split('\n')
                    template_parts.append(f"{idx}. {task_lines[0]}")
                    template_parts.extend([f"   {line}" for line in task_lines[1:]])
                else:
                    template_parts.append(f"{idx}. {task}")
            template_parts.append("")

        if self.toolkit_definition:
            template_parts.extend([
                "## 🛠️ TOOLKIT DEFINITION (工具箱定义)",
                "<!-- 定义可用的工具、触发场景、输入格式和限制条件 -->"
            ])
            for idx, tool in enumerate(self.toolkit_definition, 1):
                if '\n' in tool:
                    tool_lines = tool.split('\n')
                    template_parts.append(f"{idx}. {tool_lines[0]}")
                    template_parts.extend([f"   {line}" for line in tool_lines[1:]])
                else:
                    template_parts.append(f"{idx}. {tool}")
            template_parts.append("")

        if self.operating_logic:
            template_parts.extend([
                "## 🔄 OPERATING LOGIC (行动逻辑)",
                "<!-- 定义Agent的思考模式、任务分解逻辑和工具选择策略 -->",
                "你必须严格遵循以下行动逻辑："
            ])
            template_parts.extend([f"- {logic}" for logic in self.operating_logic])
            template_parts.append("")

        if self.mission_constraints:
            template_parts.extend([
                "## ⚠️ MISSION CONSTRAINTS (任务约束)",
                "<!-- 定义行为红线、输出格式要求和结构约束 -->",
                "你必须严格遵守以下约束："
            ])
            template_parts.extend([f"- {constraint}" for constraint in self.mission_constraints])
            template_parts.append("")

        if self.context:
            template_parts.extend([
                "## 📋 CONTEXT (背景信息)",
                "<!-- 补充的背景上下文信息 -->"
            ])
            template_parts.extend([f"{idx}. {context}" for idx, context in enumerate(self.context, 1)])
            template_parts.append("")

        if not any([self.agent_role, self.task_description, self.toolkit_definition,
                    self.operating_logic, self.mission_constraints, self.context]):
            template_parts.extend([
                "## 通用AI助手",
                "你是一个有用的AI助手，请根据用户请求提供帮助。",
                ""
            ])

        template_parts.extend(["## - 思考过程输出要求", "只有在完成思考过程后，才能输出最终答案。\n"])

        # ✅ 动态添加 FINAL ANSWER 的格式说明
        if self._requires_json_output:
            template_parts.extend([
                "## - 当你明确得到要求最终答案输出格式（结构化任务），当struct_classes被明确定义时，你不必输出'FINAL ANSWER:'",
                "你必须输出一个符合上述JSON Schema的纯JSON对象。",
                "只输出JSON内容，不包含任何解释、markdown代码块符号（如```json）、额外文本或注释。",
                "确保输出是可被解析的合法JSON格式。",
                ""
            ])
        else:
            template_parts.extend([
                "## - 最终答案标记符",
                "如果你或其他任何助手得出了最终答案或成果，请在回复前加上标记符'FINAL ANSWER:'，以便团队知道可以停止了。",
                ""
            ])


        return "\n".join(template_parts)

    def to_prompt_template(self, input_variables: Optional[List[str]] = None):
        """转换为LangChain PromptTemplate"""
        template = self._build_template()
        if input_variables is None:
            variables = re.findall(r'\{(\w+)\}', template)
            input_variables = list(dict.fromkeys(variables))
        return PromptTemplate(
            template=template,
            input_variables=input_variables
        )

    # ------------------------------ 解析字段类型和嵌套模型 ------------------------------
    def _get_field_type_str(self, field_type) -> str:
        """将字段类型转为可读字符串"""
        if field_type is None:
            return "any"

        if get_origin(field_type) is Union:
            args = get_args(field_type)
            if len(args) == 2 and type(None) in args:
                non_none_type = args[0] if args[1] is type(None) else args[1]
                return f"{self._get_field_type_str(non_none_type)}?"

        if get_origin(field_type) is list:
            item_type = get_args(field_type)[0]
            return f"List[{self._get_field_type_str(item_type)}]"

        if isinstance(field_type, type) and issubclass(field_type, BaseModel):
            return field_type.__name__

        return field_type.__name__ if hasattr(field_type, "__name__") else str(field_type)

    def _get_nested_model(self, field_type) -> Optional[Type[BaseModel]]:
        """提取嵌套的自定义Model"""
        if field_type is None:
            return None

        if get_origin(field_type) is Union:
            args = get_args(field_type)
            # 过滤掉None类型
            non_none_types = [arg for arg in args if arg is not type(None)]
            if non_none_types:
                return self._get_nested_model(non_none_types[0])

        if get_origin(field_type) is list:
            item_type = get_args(field_type)[0]
            if isinstance(item_type, type) and issubclass(item_type, BaseModel):
                return item_type
            return self._get_nested_model(item_type)

        if isinstance(field_type, type) and issubclass(field_type, BaseModel):
            return field_type

        return None


# ------------------------------ 测试示例 ------------------------------
if __name__ == "__main__":
    from langchain_core.tools import tool


    # 定义Pydantic结构（V2）
    class Step(BaseModel):
        step: int = Field(description="步骤序号（从1开始递增）")
        action: str = Field(description="具体动作（如调用工具、分析数据）")


    class Plan(BaseModel):
        """天气分析任务的步骤计划"""
        steps: List[Step] = Field(description="步骤的有序列表，需覆盖任务全流程")


    # 定义工具
    @tool
    def get_weather(location: str) -> str:
        """查询指定城市的当前天气，返回格式："当前[城市]天气[状况]，气温[温度]" """
        mock_data = {
            "深圳": "当前天气晴，气温27℃",
            "杭州": "当前天气晴，气温27℃"
        }
        return mock_data.get(location, f"未获取到{location}的天气数据")


    # 构建Prompt
    weather_prompt = ATOMPrompt()
    final_template = weather_prompt.step2_add_agent_role(
        identity="天气分析助手",
        mbti_type="ISTJ"
    ).step3_add_task_description(
        task_objective="分析深圳和杭州的天气差异"
    ).step5_add_tools(tools=[get_weather]).step7_add_struct_definition(
        struct_classes=[Plan]
    ).to_prompt_template()

    # 输出结果
    print("生成的Prompt模板：\n", final_template.template)
