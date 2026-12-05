from hello_agent.tools.async_executor import AsyncToolExecutor
from hello_agent.tools.builtin.calcultor import calculate
from hello_agent.tools.chain import ToolChain, ToolChainManager
from hello_agent.tools.registry import ToolRegistry


def demo_advanced_features():
    """演示高级功能：工具链和异步执行"""
    print("\n" + "="*60)
    print("🚀 高级功能演示 - 工具链和异步执行")
    print("="*60)

    # 创建工具注册表
    registry = ToolRegistry()
    registry.register_function("calculate", "数学计算工具", calculate)

    # 1. 工具链演示
    print("\n--- 工具链演示 ---")

    # 创建简单的工具链
    chain = ToolChain("demo_chain", "演示工具链")
    chain.add_step("calculate", "2 + 3", "step1")
    chain.add_step("calculate", "5 * 2", "step2")

    # 创建工具链管理器
    chain_manager = ToolChainManager(registry)
    chain_manager.register_chain(chain)

    # 执行工具链
    print("🔗 执行工具链...")
    result = chain_manager.execute_chain("demo_chain", "开始")
    print(f"✅ 工具链结果: {result}")

    # 2. 异步执行演示
    print("\n--- 异步执行演示 ---")

    import asyncio

    async def async_demo():
        # 创建异步执行器
        executor = AsyncToolExecutor(registry, max_workers=2)

        # 定义并行任务
        tasks = [
            {"tool_name": "calculate", "input_data": "10 + 5"},
            {"tool_name": "calculate", "input_data": "20 * 3"},
            {"tool_name": "calculate", "input_data": "100 / 4"},
        ]

        print("⚡ 并行执行多个计算任务...")
        results = await executor.execute_tools_parallel(tasks)

        print("📊 并行执行结果:")
        for result in results:
            status = "✅" if result["status"] == "success" else "❌"
            print(f"{status} {result['input_data']} = {result['result']}")

        executor.close()

    # 运行异步演示
    try:
        asyncio.run(async_demo())
    except Exception as e:
        print(f"❌ 异步执行错误: {e}")

if __name__ == "__main__":
    demo_advanced_features()