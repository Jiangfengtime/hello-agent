from dotenv import load_dotenv

from agents.simple_agent import SimpleAgent
from core.llm import HelloAgentLLM
from tools.builtin.memory_tool import MemoryTool
from tools.registry import ToolRegistry

load_dotenv()

def demo_working_memory_without_history():
    """演示2：无对话历史时，通过真实工具调用检索 working 记忆。"""
    print("🧠 演示2: 清空对话历史后验证工作记忆检索")
    print("=" * 50)
    from uuid import uuid4

    class RecordingMemoryTool(MemoryTool):
        """仅记录真实工具输入输出，不替换工具逻辑。"""
        def run(self, parameters):
            result = super().run(parameters)
            self.calls.append((dict(parameters), result))
            return result

    tool = RecordingMemoryTool(user_id=f"test_{uuid4().hex}", memory_types=["working"])
    tool.calls = []
    # 随机标记不出现在问题或系统提示词里，避免模型凭常识猜中。
    marker = uuid4().hex[:12]
    content = f"用户档案：姓名李明，职业软件工程师，专长Python，验证标记{marker}。"
    saved = tool.run({"action": "add", "content": content,
                      "memory_type": "working", "importance": 0.9})
    assert saved.startswith("✅"), saved
    tool.calls.clear()

    registry = ToolRegistry()
    registry.register_tool(tool)
    agent = SimpleAgent(
        name="工作记忆验证", llm=HelloAgentLLM(timeout=180), tool_registry=registry,
        system_prompt=(
            "回答前必须调用 [TOOL_CALL:memory:action=search,query=用户档案,memory_type=working]。"
            "根据工具返回内容回答用户的姓名、职业、专长，并原样输出验证标记。"
            "如果没有查到信息，请说不知道，不要猜测。"
        ),
    )
    assert agent.get_history() == []
    answer = agent.run("你还记得我的名字和职业吗？请结合背景给一句学习建议，并提供验证标记。")
    searches = [(p, r) for p, r in tool.calls if p.get("action") == "search"]
    assert searches, f"模型没有调用真实检索工具：{answer}"
    assert any(marker in result for _, result in searches), searches
    assert marker in answer and "李明" in answer and "软件工程师" in answer, answer
    print("\n真实检索结果：", searches)
    print("\n无历史对话的回答：", answer)
    print("\n✅ 验证通过：回答来自工作记忆检索，不依赖先前聊天历史。")
    return tool

if __name__ == "__main__":
    demo_working_memory_without_history()
