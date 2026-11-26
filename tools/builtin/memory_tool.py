"""记忆工具

为HelloAgent框架提供记忆能力的工具实现.
可以作为工具添加到任何Agent中, 让Agent具备记忆功能
"""
from typing import Optional, List

from memory.base import MemoryConfig
from tools.base import Tool


class MemoryTool(Tool):
    """
    记忆工具

    为Agent提供记忆功能:
    1. 添加记忆
    2. 检索相关记忆
    3. 获取记忆摘要
    4. 管理记忆生命周期
    """

    def __init__(
        self,
        user_id: str = "default_user",
        memory_config: MemoryConfig=None,
        memory_types: List[str] = None,
        expandable: bool = False,
    ):
        super().__init__(
            name="memory",
            description="记忆工具 - 可以存储和检索对话历史、知识和经验",
            expandable=expandable
        )

        # 初始化记忆管理器
        self.memory_config = memory_config or MemoryConfig()
        self.memory_types = memory_types or ["working", "episodic", "semantic"]

        self.memory_manager = MemoryManager(

        )