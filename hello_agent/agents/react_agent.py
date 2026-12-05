import re
from typing import Optional, List, Tuple

from hello_agent.core.agent import Agent
from hello_agent.core.config import Config
from hello_agent.core.llm import HelloAgentLLM
from hello_agent.core.message import Message
from hello_agent.tools.registry import ToolRegistry

# 默认ReAct提示词模板
DEFAULT_REACT_PROMPT = """你是一个具备推理和行动能力的AI助手. 你可以通过思考分析问题, 然后调用合适的工具来获取信息, 最终给出准确的答案.

## 可用工具
{tools}

## 工作流程
请严格按照以下格式进行回应, 每次智能执行一个步骤:

Thought: 分析问题, 确定需要什么信息, 制定研究策略.
Action: 选择合适的工具获取信息, 格式为:
- `{{tool_name}}[{{tool_input}}]`: 调用工具获取信息.
- `Finish[研究结论]`: 当你有足够信息得出结论时.

## 重要提醒
1. 每次回应必须包含Thought和Action两部分
2. 工具调用的格式必须严格遵守: 工具名[参数]
3. 只有当你确信有足够信息回答问题时, 才使用Finish
4. 如果工具返回的信息不够, 继续使用其他工具或相同工具的不同参数

## 当前任务
**Question:** {question}

## 执行历史
{history}

现在开始你的推理和行动:"""

class ReactAgent(Agent):
    """
    React (Reasoning and Acting) Agent

    结合推理和行动的智能体, 能够:
    1. 分析问题并制定行动计划
    2. 调用外部工具获取信息
    3. 基于观察结果进行推理
    4. 迭代执行直到得出最终答案

    这是一个经典的Agent范式, 特别适合需要外部信息的任务.
    """

    def __init__(
        self,
        name: str,
        llm: HelloAgentLLM,
        tool_registry: Optional[ToolRegistry] = None,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        max_steps: int = 5,
        custom_prompt: Optional[str] = None,
    ):
        """
        初始化ReAct Agent

        Args:
            name: Agent名称
            llm: LLM实例
            tool_registry: 工具注册表(可选, 如果不提供则创建空的工具注册表)
            system_prompt: 系统提示词
            config: 配置对象
            max_steps: 最大执行步数
            custom_prompt: 自定义提示词模板
        """

        super().__init__(name, llm, system_prompt, config)

        # 如果没有提供tool_registry, 创建一个空的
        if tool_registry is None:
            self.tool_registry = ToolRegistry()
        else:
            self.tool_registry = tool_registry

        self.max_steps = max_steps
        self.current_history: List[str] = []

        # 设置提示词模板: 用户自定义优先, 否则使用默认模板
        self.prompt_template = custom_prompt if custom_prompt else DEFAULT_REACT_PROMPT

    def add_tool(self, tool):
        """
        添加工具到工具注册表
        支持MCP工具的自动展开

        Args:
            tool: 工具实例(可以是普通Tool或Mcp Tool)
        """
        # 检查是否是MCP工具
        if hasattr(tool, "auto_expand") and tool.auto_expand:
            # mcp工具会自动展开为多个工具
            if hasattr(tool, "_available_tools") and tool._available_tools:
                for mcp_tool in tool._available_tools:
                    from hello_agent.tools.base import Tool
                    wrapped_tool = Tool(
                        name=f"{tool.name}_{mcp_tool['name']}",
                        description=mcp_tool.get("description", ""),
                        func= lambda input_text, t = tool, tn=mcp_tool['name']: t.run({
                            "action": "call_tool",
                            "tool_name": tn,
                            "arguments": {"input": input_text}
                        })
                    )
                    self.tool_registry.register_tool(wrapped_tool)
                print(f"✅ MCP工具 '{tool.name}' 已展开为{len(tool._available_tools)}个独立工具")
            else:
                self.tool_registry.register_tool(tool)
        else:
            self.tool_registry.register_tool(tool)

    def run(self, input_text: str, **kwargs) -> str:
        """
        运行React Agent

        Args:
            input_text: 用户问题
            **kwargs: 其他参数

        Returns:
            最终答案
        """
        # 当前任务的Action/Observation轨迹每次重置, 与Agent对象历史展开
        self.current_history = []
        current_step = 0

        print(f"\n🤖 {self.name} 开始处理问题: {input_text}")

        while current_step < self.max_steps:
            current_step += 1
            print(f"\n--- 第 {current_step} 步 ---")

            # 构建提示词
            tools_desc = self.tool_registry.get_tools_description()
            history_str = "\n".join(self.current_history)
            prompt = self.prompt_template.format(
                tools=tools_desc,
                question=input_text,
                history=history_str
            )

            # 调用LLM
            # 默认请求只有一条拼装的user消息; 不会读取基类_history或system_prompt
            messages = [{'role': 'user', 'content': prompt}]
            response_text = self.llm.invoke(messages, **kwargs)

            if not response_text:
                print("❌ 错误: LLM未能返回有效响应.")
                break

            # 解析输出: 获取Thought和Action内容
            thought, action = self._parse_output(response_text)

            if thought:
                print(f"🤔 思考:{thought}")

            if not action:
                print(f"⚠️ 警告: 未能解析出有效的Action, 流程终止.")
                break

            # 检查是否完整
            # Finish是文本协议的结束信号, 只代表模型选择结束, 不证明答案正确.
            if action.startswith("Finish["):
                final_answer = self._parse_action_input(action)
                if not final_answer.strip():
                    # 空结论不保存为成功结果，要求模型在下一步补充有效内容。
                    self.current_history.append("Observation: Finish 的结论不能为空，请提供完整答案。")
                    continue
                print(f"最终答案: {final_answer}")

                # 保存到历史记录
                self.add_message(Message(input_text, "user"))
                self.add_message(Message(final_answer, "assistant"))
                return final_answer

            # 执行工具调用
            tool_name, tool_input = self._parse_action(action)
            if not tool_name or tool_input is None:
                self.current_history.append("Observation: 无效的Action格式, 请检查.")
                continue

            print(f"🎬 行动: {tool_name}[{tool_input}]")
            # 调用工具
            observation = self.tool_registry.execute_tool(tool_name, tool_input)
            print(f"👀 观察: {observation}")

            # 更新历史
            self.current_history.append(f"Action: {action}")
            self.current_history.append(f"Observation: {observation}")

        print("⏰ 已达到最大步数, 流程终止.")
        final_answer = "抱歉, 我无法在限定步数内完成这个任务."

        # 保存到历史记录
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(final_answer, "assistant"))

        return final_answer

    def _parse_output(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """分离 Thought 与第一条完整 Action，保留动作参数中的换行。"""
        # MULTILINE 让 ^ 匹配每一行开头；空格用 [ \t]，避免误吞下一行。
        action_header = re.search(r"^[ \t]*Action:[ \t]*", text, re.MULTILINE)
        if not action_header:
            return None, None

        # 思考可以跨行，但只读取 Action 标签之前的部分。
        thought_text = text[:action_header.start()]
        thought_match = re.search(
            r"^[ \t]*Thought:[ \t]*(.*)", thought_text, re.MULTILINE | re.DOTALL
        )
        thought = thought_match.group(1).strip() if thought_match else None

        # 不按行截断：Finish 的研究结论常包含多段文字和 Markdown 引用。
        name, argument = self._parse_action(text[action_header.end():].strip())
        action = f"{name}[{argument}]" if name is not None else None
        return thought, action

    def _parse_action(self, action_text: str) -> Tuple[Optional[str], Optional[str]]:
        """解析第一条完整的 Tool[参数]，支持换行和参数内嵌套的方括号。"""
        match = re.match(r"([\w.-]+)[ \t]*\[", action_text.strip())
        if not match:
            return None, None

        text = action_text.strip()
        start = match.end()
        depth = 1  # 已读到最外层 [，找到与它配对的 ] 才算动作结束。
        quote = None
        escaped = False
        previous_nonspace = ""
        for index in range(start, len(text)):
            char = text[index]
            if quote:
                # JSON/字符串参数中的括号属于普通字符，不参与外层括号配对。
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
                continue

            # 仅在参数/字段的起始位置识别引号，避免把 I'm 等词中的撇号当成字符串起点。
            if char in {'"', "'"} and (not previous_nonspace or previous_nonspace in "[{,:="):
                quote = char
            elif char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    # 返回第一条闭合动作，不把模型自行生成的 Observation 或后续动作拼进参数。
                    return match.group(1), text[start:index]
            if not char.isspace():
                previous_nonspace = char

        # 缺少右括号通常是输出被截断；不把不完整结论当作成功答案。
        return None, None

    def _parse_action_input(self, action_text: str) -> str:
        """复用同一套括号解析，从完整动作中提取最终答案。"""
        _, argument = self._parse_action(action_text)
        return argument if argument is not None else ""
