from dotenv import load_dotenv

from hello_agent.agents.simple_agent import SimpleAgent
from hello_agent.core.llm import HelloAgentLLM
from hello_agent.tools.builtin.memory_tool import MemoryTool
from hello_agent.tools.registry import ToolRegistry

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

def demo_episodic_memory():
    """真实验证情景记忆：SQLite 保存原文，Qdrant 保存向量，新工具重新检索。"""
    from uuid import uuid4

    print("🧠 Episodic 记忆：真实写入与重新检索验证")
    print("=" * 50)
    marker = uuid4().hex[:12]
    user_id = f"episodic_demo_{marker}"
    content = f"今天李明完成了 Python 机器学习课程的第一个实验，使用 sklearn 训练分类模型。验证标记{marker}。"
    tool = MemoryTool(user_id=user_id, memory_types=["episodic"])
    # 显式指定 episodic，不让模型选择类型，也不依赖对话历史。
    result = tool.run({"action": "add", "content": content,
                       "memory_type": "episodic", "importance": 0.9})
    print("写入结果：", result)
    assert result.startswith("✅"), result

    episodic = tool.memory_manager.memory_types["episodic"]
    docs = episodic.doc_store.search_memories(user_id=user_id, memory_type="episodic")
    assert any(doc["content"] == content for doc in docs), "SQLite 未保存原文"
    memory_id = next(doc["memory_id"] for doc in docs if doc["content"] == content)
    # 直接读取实际 Qdrant point，避免向量写入异常被内部捕获后误判成功。
    points = episodic.vector_store.client.retrieve(
        collection_name=episodic.vector_store.collection_name,
        ids=[memory_id], with_payload=True,
    )
    assert points and points[0].payload.get("content") == content, "Qdrant 未保存对应记忆"
    print("SQLite 与 Qdrant 写入验证通过，记忆 ID：", memory_id)

    # 新工具没有旧的 episodes 缓存，必须通过持久化存储重新获取数据。
    new_tool = MemoryTool(user_id=user_id, memory_types=["episodic"])
    recalled = new_tool.run({"action": "search", "query": content,
                              "memory_type": "episodic", "limit": 5})
    print("重新检索结果：", recalled)
    assert recalled.startswith("🔍 找到 ") and marker in recalled, recalled
    memories = new_tool.memory_manager.retrieve_memories(
        query=content, memory_types=["episodic"], limit=5,
    )
    assert any(m.id == memory_id and m.content == content for m in memories), (
        "新工具未从持久化存储检索到对应记忆"
    )
    print("✅ Episodic 记忆真实写入与检索验证通过")
    # 保留测试记录，方便到 Qdrant 控制台按 user_id 检查。
    print("控制台筛选 user_id：", user_id)
    return new_tool



if __name__ == "__main__":
    # demo_working_memory_without_history()
    demo_episodic_memory()
