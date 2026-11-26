from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from hello_agents.context.builder import count_tokens

from tools.builtin.memory_tool import MemoryTool


@dataclass
class ContextPacket:
    """上下文信息包"""
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    token_count: int = 0

    relevance_score: float = 0.0

    def __post_init__(self):
        """自动计算token数"""
        if self.token_count == 0:
            self.token_count = count_tokens(self.content)

@dataclass
class ContextConfig:
    """上下文构建配置"""
    max_tokens: int = 8000 # 总预算
    reserve_ratio: float = 0.15 # 生成余量(10-20%)
    min_relevance: float = 0.3 # 最小相关性阈值
    enable_mmr: bool = True # 启动最大边际相关性(多样性)
    mmr_lambda: float = 0.7 # MMR平衡餐素(0-纯多样性, 1-纯相关性)
    system_prompt_template: str = "" # 系统提示词模板
    enable_compression: bool = True # 启动压缩

    def get_available_tokens(self) -> int:
        """获取可用token预算(扣除余量)"""
        return int(self.max_tokens * (1 - self.reserve_ratio))


class ContextBuilder:
    """
    上下文构造器 - GSSC流水线

    用法展示:
    ```python
    builder = ContextBuilder(
        memory_tool=memory_tool,
        rag_tool=rag_tool,
        config=ContextConfig(max_tokens=8000)
    )

    context = builder.build(
        user_query="用户问题",
        conversation_history=[...],
        system_instructions="系统指令"
    )
    ```
    """

    def __init__(
        self,
        memory_tool: Optional[MemoryTool] = None,
            rag_tool: Optional[RAGTool] = None,
                 )


