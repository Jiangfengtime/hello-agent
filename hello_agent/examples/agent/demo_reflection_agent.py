from dotenv import load_dotenv

from hello_agent.agents.reflection_agent import ReflectionAgent
from hello_agent.core.llm import HelloAgentLLM

load_dotenv()

def demo_common_reflection_agent():
    """演示ReflectionAgent - 自我反思与迭代优化"""
    print("\n" + "=" * 60)
    print("🔄 ReflectionAgent 演示 - 自我反思与迭代优化的Agent")
    print("=" * 60)

    # 反思会携带完整初稿，非流式请求可能需要更久；仅调整此示例的等待时间。
    # max_iterations 限制反思轮数，timeout 限制单次模型请求的等待时间（秒）。
    llm = HelloAgentLLM(timeout=180)

    # 1. 默认配置演示
    print("\n--- 默认配置 ---")
    default_agent = ReflectionAgent(
        name="通用助手",
        llm=llm,
        max_iterations=2
    )

    task1 = "解释什么是递归算法，并给出一个简单的例子"
    print(f"\n🎯 任务: {task1}")
    try:
        response = default_agent.run(task1)
        print(f"\n✅ 默认配置结果:\n{response}")
        return response
    except Exception as e:
        print(f"❌ 错误: {e}")
        raise  # 保留异常堆栈，避免示例报错后仅返回 None。



def demo_custom_reflection_agent():

    # 2. 自定义配置演示 - 代码生成专家
    print("\n--- 自定义配置：代码生成专家 ---")
    code_prompts = {
        "initial": """
你是一位资深的程序员。请根据以下要求编写代码：

要求: {task}

请提供完整的代码实现，包含必要的注释和文档。
""",
        "reflect": """
你是一位严格的代码评审专家。请审查以下代码：

# 原始任务: {task}
# 待审查的代码: {content}

请分析代码的质量，包括算法效率、可读性、错误处理等。
如果代码质量良好，请回答"无需改进"。否则请提出具体的改进建议。
""",
        "refine": """
请根据代码评审意见优化你的代码：

# 原始任务: {task}
# 上一轮代码: {last_attempt}
# 评审意见: {feedback}

请提供优化后的代码。
"""
    }

    llm = HelloAgentLLM(timeout=180)

    code_agent = ReflectionAgent(
        name="代码专家",
        llm=llm,
        custom_prompts=code_prompts,
        max_iterations=2
    )

    task2 = "编写一个Python函数，找出1到n之间所有的素数 (prime numbers)。"
    print(f"\n🎯 任务: {task2}")
    try:
        response = code_agent.run(task2)
        print(f"\n✅ 代码专家结果:\n{response}")
    except Exception as e:
        print(f"❌ 错误: {e}")


def demo_custom_vs_default():
    """演示自定义配置 vs 默认配置的对比"""
    print("\n" + "="*60)
    print("⚖️ 自定义配置 vs 默认配置对比演示")
    print("="*60)

    llm = HelloAgentLLM(timeout=180)

    task = "设计一个简单的待办事项管理应用"

    # 默认配置
    print("\n--- 使用默认配置的ReflectionAgent ---")
    default_agent = ReflectionAgent(
        name="默认助手",
        llm=llm,
        max_iterations=1
    )

    print(f"🎯 任务: {task}")
    try:
        default_result = default_agent.run(task)
        print(f"\n✅ 默认配置结果:\n{default_result}")
    except Exception as e:
        print(f"❌ 错误: {e}")

    # 自定义配置 - 产品经理专家
    print("\n--- 使用自定义配置的产品经理专家 ---")
    product_prompts = {
        "initial": """
你是一位资深的产品经理。请分析以下产品需求：

需求: {task}

请提供详细的产品设计方案，包括：
1. 用户画像分析
2. 核心功能规划
3. 技术实现建议
4. 商业价值评估
""",
        "reflect": """
请审查以下产品设计方案的质量：

# 设计需求: {task}
# 设计方案: {content}

请从以下角度评估：
- 用户需求匹配度
- 功能完整性和逻辑性
- 技术实现可行性
- 市场竞争力

如果设计已经很好，请回答"无需改进"。
""",
        "refine": """
请根据评审意见优化产品设计方案：

# 原始需求: {task}
# 当前方案: {last_attempt}
# 评审意见: {feedback}

请提供优化后的设计方案。
"""
    }

    product_agent = ReflectionAgent(
        name="产品经理",
        llm=llm,
        custom_prompts=product_prompts,
        max_iterations=1
    )

    print(f"🎯 任务: {task}")
    try:
        custom_result = product_agent.run(task)
        print(f"\n✅ 产品经理专家结果:\n{custom_result}")
    except Exception as e:
        print(f"❌ 错误: {e}")

    print("\n--- 对比总结 ---")
    print("✅ 通过自定义提示词，Agent能够：")
    print("1. 更专业地处理特定领域的任务")
    print("2. 提供更有针对性的分析和建议")
    print("3. 适应不同的工作流程和输出格式")
    print("4. 体现专业角色的思维方式")





if __name__ == "__main__":
    # demo_common_reflection_agent()
    # demo_custom_reflection_agent()
    demo_custom_vs_default()
