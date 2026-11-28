
"""
MCP 协议工具函数

提供上下文管理、消息解析等辅助功能
这些函数主要用于处理MCP协议等数据结构
"""
import json
from typing import Optional, Dict, List, Any, Union


def create_context(
        messages: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, str]]] = None,
        resources: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    创建MCP上下文对象

    Args:
        messages: 消息列表
        tools: 工具列表
        resources: 资源列表
        metadata: 元数据

    Returns:
        上下文字典

    Examples:
        >>> context = create_context(
        ...     messages=[{"role": "user", "content": "Hello"}],
        ...     tools=[{"name": "calculator", "description": "计算器"}]
        ... )
    """

    return {
        "messages": messages or [],
        "tools": tools or [],
        "resources": resources or [],
        "metadata": metadata or {},
    }



def parse_context(context: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    解析MCP上线文
    Args:
        context: 上下文字符串或字典

    Returns:
        解析后到上下文字段

    Raises:
        ValueError: 如果上下文格式无效

    Examples:
        >>> context_str = '{"messages": [], "tools": []}'
        >>> parsed = parse_context(context_str)

    """
    if isinstance(context, str):
        try:
            context = json.loads(context)
        except json.JSONDecodeError as e:
            raise ValueError("Invalid JSON context: {e}")

    if not isinstance(context, dict):
        raise ValueError("Context must be a dictionary or JSON string")

    # 确保必需字段存在
    for field in ["messages", "tools", "resources"]:
        context.setdefault(field, [])
    context.setdefault("metadata", {})

    return context


def create_error_response(
        error_message: str,
        error_code: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    创建错误响应

    Args:
        error_message: 错误消息
        error_code: 错误代码
        details: 错误详情

    Returns:
        错误响应字典

    Examples:
        >>> error = create_error_response("Tool not found", "TOOL_NOT_FOUND")

    """
    response = {
        "error": {
            "message": error_message,
            "code": error_code or "UNKNOWN_ERROR"
        }
    }

    if details:
        response['error']['details'] = details

    return response

def create_success_response(
        data: Any,
        metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    创建成功响应

    Args:
        data: 响应数据
        metadata: 元数据

    Returns:
        成功响应字典

    Examples:
        >>> response = create_success_response({"result": 42})
    """
    response = {
        "success": True,
        "data": data,
    }
    if metadata:
        response['metadata'] = metadata
    return response


__all__ = [
    "create_context",
    "create_error_response",
    "create_success_response",
]




















