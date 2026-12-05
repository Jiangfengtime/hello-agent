from dotenv import load_dotenv

from hello_agent.agents.plan_solve_agent import PlanAndSolveAgent
from hello_agent.agents.react_agent import ReactAgent
from hello_agent.agents.reflection_agent import ReflectionAgent
from hello_agent.agents.simple_agent import SimpleAgent
from hello_agent.core.llm import HelloAgentLLM
from hello_agent.tools.builtin.calcultor import calculate
from hello_agent.tools.builtin.search_tool import search
from hello_agent.tools.registry import ToolRegistry

load_dotenv()

def interactive_demo():
    """交互式演示"""
    print("\n" + "="*60)
    print("🎮 交互式演示 - 选择Agent类型进行对话")
    print("="*60)

    # 创建LLM实例
    llm = HelloAgentLLM()

    # 创建工具注册表（为ReAct Agent准备）
    tool_registry = ToolRegistry()
    tool_registry.register_function("search", "网页搜索工具", search)
    tool_registry.register_function("calculate", "数学计算工具", calculate)

    # 创建不同类型的Agent（展示默认配置的简洁性）
    agents = {
        "1": SimpleAgent("简单助手", llm, "你是一个有用的AI助手。"),
        "2": ReactAgent("工具助手", llm, tool_registry, max_steps=3),
        "3": ReflectionAgent("反思助手", llm, max_iterations=2),
        "4": PlanAndSolveAgent("规划助手", llm)
    }

    print("\n请选择Agent类型:")
    print("1. SimpleAgent - 基础对话")
    print("2. ReActAgent - 工具调用")
    print("3. ReflectionAgent - 反思改进")
    print("4. PlanAndSolveAgent - 规划执行")
    print("\n💡 提示：所有Agent都使用默认配置，展示开箱即用的效果")

    while True:
        choice = input("\n请输入选择 (1-4) 或 'quit' 退出: ").strip()

        if choice.lower() in ['quit', 'exit', '退出']:
            break

        if choice not in agents:
            print("❌ 无效选择，请输入1-4")
            continue

        agent = agents[choice]
        print(f"\n✅ 已选择: {agent.name}")

        while True:
            user_input = input(f"\n与{agent.name}对话 (输入'back'返回选择): ")

            if user_input.lower() == 'back':
                break

            try:
                response = agent.run(user_input)
                print(f"\n{agent.name}: {response}")
            except Exception as e:
                print(f"❌ 错误: {e}")

    print("\n👋 再见！")


if __name__ == "__main__":
    interactive_demo()