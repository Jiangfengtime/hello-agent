import os
import subprocess
from pathlib import Path
from typing import List

from anthropic import Anthropic
from anthropic.types import ToolParam
from dotenv import load_dotenv

load_dotenv(override=True)

WORKDIR = Path.cwd()

BASE_URL = os.getenv("ANTHROPIC_BASE_URL")
API_KEY = os.getenv("ANTHROPIC_API_KEY")
MODEL = os.getenv("ANTHROPIC_MODEL")

client = Anthropic(base_url=BASE_URL, auth_token=API_KEY)

ENVIRONMENT_PROMPT = (
    "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, not Unix"
    "Bash or PowerShell sync"
    if os.name == "nt"
    else "Unix-like: the bash tool runs the system shell"
)

SYSTEM = (f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
          "Use tools to solve tasks. Act, don't explain.")

def safe_path(p: str) -> Path:
    """ safe_path() 方法是为了把文件操作限制在指定工作目录及其子目录内，防止访问工作目录之外的文件。"""
    # 先消解 .. 和符号链接，再检查实际目标。即使传入绝对路径，也要经过下面的范围判断。
    path = (WORKDIR / p).resolve() # .resolve()：解析成绝对路径
    # is_relative_to: 判断path是否在WORKDIR目录下.
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

def run_bash(command: str) -> str:
    dangerous = ['rm -rf /', 'sudo', 'shutdown', 'reboot', '> /dev/']
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"

    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR, capture_output=True,
           text=True, errors="replace", timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout(120s)"


def run_read(path: str, limit: int = None) -> str:
    try:
        text = safe_path(path).read_text(encoding="utf-8")
        lines = text.splitlines()
        # limit 只限制返回的行数，此时文件已经全部读入内存。
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    try:
        fp = safe_path(path)
        # 先补齐缺失的父目录。write_text 会覆盖已有文件的全部内容。
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"

def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        fp = safe_path(path)
        content = fp.read_text(encoding="utf-8")
        # 用原文定位修改位置。找不到时直接返回，避免按过期内容写回文件。
        if old_text not in content:
            return f"Error: Text not found in {path}"
        # 最后一个参数 1 表示只替换第一次匹配，重复片段需要提供更多上下文来定位。
        fp.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"

def run_glob(pattern: str) -> str:
    import glob as g
    try:
        # 相对模式从 WORKDIR 开始匹配，用集合去重并过滤解析后位于工作区外的路径。
        matches = sorted({
            match for match in g.glob(pattern, root_dir=WORKDIR, recursive=True)
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR)
        })
        # 排序后只展示前 200 条，命中过多时可让模型缩小搜索范围。
        shown = matches[:200]
        if len(matches) > 200:
            shown.append("... (more matches omitted; narrow the pattern)")
        return "\n".join(shown) if shown else "(no matches)"
    except Exception as e:
        return f"Error: {e}"

TOOLS: List[ToolParam] = [
    {
        "name": "bash",
        "description": "Run a shell command.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
            },
            "required": ["command"],
        }
    },
    {
        "name": "read_file",
        "description": "Read a file contents.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["path"],
        }
    },
    {
        "name": "write_file",
        "description": "Write content to file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        }
    },
    {
        "name": "edit_file",
        "description": "Replace exact text in file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
        }
    },
    {
        "name": "glob",
        "description": "Find files matching a glob pattern; ** matches recursively.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
            },
            "required": ["pattern"],
        }
    }
]


# 工具名把发给模型的参数定义与本地函数关联起来。字典保存函数本身，查到后再调用。
TOOL_HANDLERS = {"bash": run_bash, "read_file": run_read,
    "write_file":run_write, "edit_file":run_edit, "glob":run_glob}

def agent_loop(messages: list):
    while True:
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages, tools=TOOLS, max_tokens=8000
        )

        messages.append({ "role": "assistant", "content": response.content})

        tool_calls = [
            block for block in response.content if block.type == 'tool_use'
        ]

        if not tool_calls:
            return

        results = []
        for tool_block in tool_calls:
            # 依次按名称查找处理函数，未知名称也会生成一条结果返回给模型。
            handler = TOOL_HANDLERS.get(tool_block.name)
            # 例如 read_file 的参数字典经 ** 解包后，相当于调用 run_read(path="a.py", limit=10)。
            output = handler(**tool_block.input) if handler else f"Unknown tool: {tool_block.name}"
            print(f"> {tool_block.name}: {output[:200]}")
            results.append({
                "type": "tool_result",
                "tool_use_id": tool_block.id,
                "content": output,
            })
        # 将同一条模型回复触发的所有结果一起追加，下一次模型请求才能看到这些结果。
        messages.append({ "role": "user", "content": results})


if __name__ == "__main__":
    print("s02: Tool Use")
    print("Enter a question, press Enter to send. Type q/quit/exit to quit.")

    history = []
    while True:
        try:
            query = input("请输入您的问题>>").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ('q', 'quit', 'exit'):
            break

        history.append({"role": "user", "content": query})
        agent_loop(history)
        response_content = history[-1]["content"]
        for block in response_content:
            if getattr(block, 'type', None) == 'text':
                print(block.text)

        print()
