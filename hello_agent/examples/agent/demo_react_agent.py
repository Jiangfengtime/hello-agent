from dotenv import load_dotenv

from hello_agent.agents.react_agent import ReactAgent
from hello_agent.core.llm import HelloAgentLLM
from hello_agent.tools.builtin.calcultor import calculate
from hello_agent.tools.builtin.search_tool import search
from hello_agent.tools.registry import ToolRegistry

load_dotenv()

RESEARCH_PROMPT = """
你是一个专业的研究助手, 擅长信息收集和分析

可用工具如下:
{tools}

请按照以下格式进行研究:

Thought: 分析问题, 确定需要什么信息, 指定研究策略.
Action: 选择合适的工具获取信息, 格式为:
- `{{tool_name}}[{{tool_input}}]`: 调用工具获取信息.
- `Finish[研究结论]`: 当你有足够信息得出结论时.

研究问题: {question}
已完成的研究: {history}
"""


def demo_default_react_agent():
    """演示ReAct Agent - 推理与行动结合"""

    tool_registry = ToolRegistry()

    # 注册工具
    tool_registry.register_function(
        name="search",
        description="你是一个网页搜索引擎. 当你需要回答关于时事、事实以及在你的知识库中找不到的信息时, 应使用此工具",
        func=search
    )

    tool_registry.register_function(
        name="calculate",
        description="执行数学计算, 支持基本运算、数据函数等. 例如: 2+3*4, sqrt(16), sin(pi/2)等",
        func=calculate
    )

    default_agent = ReactAgent(
        name="通用助手",
        llm=HelloAgentLLM(),
        tool_registry=tool_registry,
        max_steps=10
    )
    task1 = "计算 15 * 23 + 45 的结果"
    print(f"\n 任务: {task1}")
    try:
        response = default_agent.run(task1)
        print(f"\n✅ 默认配置结果: {response}")
    except Exception as e:
        print(f"❌ 错误: {e}")

def demo_research_react_agent():
    tool_registry = ToolRegistry()

    # 注册工具
    tool_registry.register_function(
        name="search",
        description="你是一个网页搜索引擎. 当你需要回答关于时事、事实以及在你的知识库中找不到的信息时, 应使用此工具",
        func=search
    )

    tool_registry.register_function(
        name="calculate",
        description="执行数学计算, 支持基本运算、数据函数等. 例如: 2+3*4, sqrt(16), sin(pi/2)等",
        func=calculate
    )

    research_agent = ReactAgent(
        name="研究助手",
        llm=HelloAgentLLM(),
        tool_registry=tool_registry,
        custom_prompt=RESEARCH_PROMPT,
        max_steps=10
    )
    task2 = "搜索一下最新的人工智能发展趋势"
    print(f"\n🎯 任务: {task2}")

    try:
        response = research_agent.run(task2)
        print(f"\n✅ 研究助手结果: {response}")
        # 既可直接运行看打印，也可在调试器/测试里接收完整研究结论。
        return response
    except Exception as e:
        print(f"❌ 错误: {e}")
        raise  # 让真正的接口错误可见，避免仅打印后隐式返回 None。

if __name__ == "__main__":
    demo_default_react_agent()
    demo_research_react_agent()




