"""研究工具链的真实服务测试：真实搜索、模型提取表达式、本地计算，无 mock。

项目根目录运行：python -m pytest examples/agent/demo_tool_chain.py -s
也可直接运行模块：python -m examples.agent.test_tool_chain
搜索依赖网络和本地 .env 中的服务配置。
"""
import json
import re

from dotenv import load_dotenv

from hello_agent.tools.builtin.calcultor import calculate
from hello_agent.tools.builtin.search_tool import SearchTool
from hello_agent.tools.chain import ToolChain
from hello_agent.tools.registry import ToolRegistry
from hello_agent.core.llm import HelloAgentLLM

load_dotenv()

class TestResearchToolChain:

    def test_real_search_then_calculate(self):
        # 显式指定项目 .env，避免 PyCharm 的工作目录影响配置加载。
        registry = ToolRegistry()
        search_tool = SearchTool()
        llm = HelloAgentLLM(timeout=180)
        calls = []
        search_payloads = []

        def real_search(query: str) -> str:
            calls.append(("search", query))
            # 结构化返回便于断言真实来源，防止错误提示字符串被误判为成功。
            payload = search_tool.run({"input": query, "mode": "structured"})
            assert isinstance(payload, dict) and payload.get("results"), "未取得有效搜索来源"
            search_payloads.append(payload)
            # ToolChain 接口返回字符串；将完整搜索结果写入上下文供检查。
            return json.dumps(payload, ensure_ascii=False)

        def extract_expression(prompt: str) -> str:
            calls.append(("extract_expression", prompt))
            # 不设置过小的输出额度，部分推理模型会先消耗推理 token 再生成正文。
            response = llm.invoke([{"role": "user", "content": prompt}])
            expression = (response or "").strip()
            # 拒绝解释文本、资料不足和模型生成的程序代码，不使用 eval。
            assert re.fullmatch(r"[0-9\s.+*/()\-]+", expression), (
                f"模型没有返回有效算式：{expression}"
            )
            return expression

        def real_calculate(expression: str) -> str:
            calls.append(("calculate", expression))
            return calculate(expression)

        registry.register_function("search", "真实网页搜索", real_search)
        registry.register_function("extract_expression", "根据搜索资料生成算式", extract_expression)
        registry.register_function("calculate", "计算数学表达式", real_calculate)

        chain = create_research_chain()
        question = "搜索地球和月球的平均半径（单位公里），计算地球平均半径约为月球的多少倍？"
        context = {}
        result = chain.execute(registry, question, context)

        print("\n搜索结果：", context.get("search_result"))
        print("计算结果：", context.get("calc_result"))
        print("依据搜索资料生成的算式：", context.get("expression"))
        print("最终返回：", result)
        print("调用顺序：", calls)

        assert len(chain.steps) == 3
        assert [name for name, _ in calls] == ["search", "extract_expression", "calculate"]
        assert calls[0][1] == question
        # 证明模型收到真实搜索输出，且计算器收到模型生成的算式。
        assert question in calls[1][1]
        assert context["search_result"] in calls[1][1]
        assert calls[2][1] == context["expression"]
        assert context["input"] == question
        # 两个天体平均半径之比约 3.67；范围容纳来源数值的四舍五入差异。
        assert 3.5 < float(context["calc_result"]) < 3.9, context
        assert result == context["calc_result"]

        assert len(search_payloads) == 1, "搜索工具没有成功返回"
        payload = search_payloads[0]
        assert isinstance(payload, dict), "搜索返回格式异常"
        assert payload.get("results"), (
            f"没有取得搜索来源，请检查网络及搜索配置；提示：{payload.get('notices')}"
        )
        assert any(
            item.get("url", "").startswith(("https://", "http://"))
            for item in payload["results"]
        ), "搜索结果缺少有效来源链接"
        assert json.loads(context["search_result"]) == payload

# 便捷函数
def create_research_chain() -> ToolChain:
    """创建研究工具链：搜索 -> 提取计算表达式 -> 计算。

    注册表需提供 search、extract_expression、calculate 三个工具。
    extract_expression 负责根据问题与搜索资料生成计算器可识别的表达式。
    """
    chain = ToolChain(
        name="research_and_calculate",
        description="搜索信息并进行相关计算"
    )

    # 步骤1: 搜索信息
    chain.add_step(
        tool_name="search",
        input_template="{input}",
        output_key="search_result"
    )

    # 步骤2: 搜索资料是自然语言，先结合原问题提取数字并构造表达式。
    chain.add_step(
        tool_name="extract_expression",
        input_template=(
            "根据原始问题和搜索资料生成一个数学表达式。\n"
            "原始问题：{input}\n搜索资料：\n{search_result}\n"
            "只使用资料中有依据的数值，统一单位。只输出数字、四则运算符和括号，"
            "不要解释、代码块或等号。如果资料不足，输出 INSUFFICIENT_DATA。"
        ),
        output_key="expression"
    )

    # 步骤3: 引用上一步输出，计算输入随搜索内容和问题变化。
    chain.add_step(
        tool_name="calculate",
        input_template="{expression}",
        output_key="calc_result"
    )

    return chain


if __name__ == "__main__":
    TestResearchToolChain().test_real_search_then_calculate()
