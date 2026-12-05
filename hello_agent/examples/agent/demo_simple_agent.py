from dotenv import load_dotenv

from hello_agent.agents.simple_agent import SimpleAgent
from hello_agent.core.llm import HelloAgentLLM

load_dotenv()


def demo_simple_agent():
    """演示SimpleAgent"""
    print("🤖 SimpleAgent演示 - 基础对话Agent")

    agent = SimpleAgent(
        name="助手",
        llm = HelloAgentLLM(),
        system_prompt="你是一个有用的AI助手, 请用中文回答问题"
    )

    test_questions = [
        "你好, 请介绍一下自己",
        "什么是人工智能?",
        "请用一句话总结机器学习的核心思想"
    ]

    for question in test_questions:
        print(f"\n用户: {question}")
        try:
            response = agent.run(question)
            print(f"助手: {response}")
            print("=" * 60)
        except Exception as e:
            print(f"❌ 错误: {e}")

if __name__ == "__main__":
    demo_simple_agent()