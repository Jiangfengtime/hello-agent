import ast
import json
import os
import re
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

SYSTEM = (
    f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
    "Before starting any multi-step task, use todo_write to plan your steps. "
    "Update status as you go."
)




class TodoManager:
    def __init__(self):
        # 清单保存在当前进程的这个实例里，程序重启后会重新从空列表开始。
        self.items: list[dict] = []

    def update(self, todos: list | str) -> str:
        # 兼容模型把数组编码成字符串的情况，先尝试 JSON，再尝试 Python 字面量。
        if isinstance(todos, str):
           try:
               todos = json.loads(todos)
           except json.JSONDecodeError:
               try:
                   todos = ast.literal_eval(todos)
               except (SystemError, ValueError) as e:
                   raise ValueError("todos must be a list or Json array string") from e
        if not isinstance(todos, list):
           raise ValueError("todos must be a list")

        if len(todos) > 20:
            raise ValueError("Max 20 todos allowed")

        # 先在临时列表中校验整批数据，任一条不合格都会保留原清单。
        validated = []
        in_progress_count = 0
        for i, todo in enumerate(todos):
            if not isinstance(todo, dict):
                raise ValueError(f"todos[{i}] must be an object")

            content = str(todo.get("content", "")).strip()            # 步骤内容
            status = str(todo.get("status", "pending")).lower() # 步骤状态
            if not content:
                raise ValueError(f"todos[{i}] requires content")
            if status not in ('pending', 'in_progress', 'completed'):
                raise ValueError(f"todos[{i}] has invalid status '{status}'")
            if status == 'in_progress':
                in_progress_count += 1
            validated.append({"content": content, "status": status})

        # 允许暂时没有进行中的步骤，同时进行的步骤最多一个。
        if in_progress_count > 1:
            raise ValueError("Only one task can be in_progress at a time")
        # 每次提交都会替换整份清单，模型更新单个步骤时也需要带上其他步骤。
        self.items = validated
        return self.render()

    def render(self) -> str:
        if not self.items:
            return "No todos."
        lines = []
        for todo in self.items:
            marker = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}[todo["status"]]
            lines.append(f"{marker}  {todo['content']}")

        # 布尔值参与求和时 True 算 1，False 算 0，因此总和就是已完成条数。
        done = sum(todo['status'] == 'completed' for todo in self.items)
        lines.append(f"\n({done}/{len(self.items)} completed)")
        return "\n".join(lines)


# 多轮调用共享同一个管理器，更新和展示操作访问的是同一份清单。
TODO = TodoManager()


def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

def run_bash(command: str) -> str:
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
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    try:
        fp = safe_path(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"

def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        fp = safe_path(path)
        content = fp.read_text(encoding="utf-8")
        if old_text not in content:
            return f"Error: Text not found in {path}"
        fp.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"

def run_glob(pattern: str) -> str:
    import glob as g
    try:
        matches = sorted({
            match for match in g.glob(pattern, root_dir=WORKDIR, recursive=True)
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR)
        })
        shown = matches[:200]
        if len(matches) > 200:
            shown.append("... (more matches omitted; narrow the pattern)")
        return "\n".join(shown) if shown else "(no matches)"
    except Exception as e:
        return f"Error: {e}"

def run_todo_write(todos: list | str) -> str:
    try:
        output = TODO.update(todos)
    except ValueError as e:
        return f"Error: {e}"
    print(f"Current Tasks: {output}")
    return output


TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file":run_write,
    "edit_file":run_edit, "glob":run_glob, "todo_write":run_todo_write
}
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
    },
    {
        "name": "todo_write",
        "description": "Create and manage a task list for your current coding session.",
        "input_schema": {
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "maxItems": 20,
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {
                                "type": "string",
                                "minLength": 1,
                            },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"]
                            },
                        },
                        "required": ["content", "status"],
                    }
                }
            },
            "required": ["todos"],
        }
    }
]

HOOKS = {"UserPromptSubmit": [], "PreToolUse": [], "PostToolUse": [], "Stop": []}

def register_hooks(event: str, callback):
    HOOKS[event].append(callback)

def trigger_hooks(event: str, *args):
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:
            return result
    return None


# 三个门禁:
# 门禁1: 禁用危险操作, 无需用户审批
DENY_LIST = ['rm -rf /', 'sudo', 'shutdown', 'reboot', 'mkfs', 'dd if=', '> /dev/sda']
DESTRUCTIVE_COMMAND_WORD = re.compile(r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])")
DESTRUCTIVE = ['rm ', '> /etc/', 'chmod 777']

def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))

def check_deny_list(command: str) -> str | None:
    for pattern in DENY_LIST:
        if pattern in command:
            return f"Blocked: '{pattern}' is on the deny list"
    return None

def permission_hook(block):
    if block.name == 'bash':
        command = block.input.get('command', '')
        reason = check_deny_list(command)
        if reason:
            print(f"    {reason}")
            return False

        if contains_destructive_command(command) or any(kw in command for kw in DESTRUCTIVE):
            print(f" [permission] Potentially destructive command")
            print(f"    Tool: {block.name}({block.input})")
            choice = input("    Allow? [y/N] ").strip().lower()
            if choice not in ('y', 'yes'):
                return "Permission denied by user"

    if block.name in ('read_file', 'write_file', 'edit_file'):
        path = block.input.get('path', '')
        if not (WORKDIR / path).resolve().is_relative_to(WORKDIR):
            print(f" [permission] Access outside workspace")
            print(f"    Tool: {block.name}({block.input})")
            choice = input("    Allow? [y/N] ").strip().lower()
            if choice not in ('y', 'yes'):
                return "Permission denied by user"
    return None

def log_hook(block):
    args_preview = str(list(block.input.values())[:2])[:60]
    print(f" [HOOK] {block.name}({args_preview})")
    return None


def large_output_hook(block, output):
    if len(str(output)) > 100000:
        print(f" [HOOK] Large output from {block.name}: {len(str(output))} chars")
    return None

def context_inject_hook(query: str):
    print(f" [HOOK] UserPromptSubmit: working in {WORKDIR}")


def summary_hook(messages: list):
    tool_count = sum(1 for m in messages
        for b in (m.get("content") if isinstance(m.get("content"), list) else [])
        if isinstance(b, dict) and b.get("type") == "tool_result")
    print(f"[HOOK] Stop: session used {tool_count} tool calls")
    return None

register_hooks("UserPromptSubmit", context_inject_hook)
register_hooks("PreToolUse", permission_hook)
register_hooks("PreToolUse", log_hook)
register_hooks("PostToolUse", large_output_hook)
register_hooks("Stop", summary_hook)


def agent_loop(messages: list):
    # 计数器跟随本次用户提问，每次重新进入 agent_loop 都从零开始。
    rounds_since_todo = 0
    while True:
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages, tools=TOOLS, max_tokens=8000
        )
        messages.append({"role": "assistant", "content": response.content})

        tool_calls = [
            block for block in response.content if block.type == 'tool_use'
        ]
        if not tool_calls:
            force = trigger_hooks("Stop", messages)
            if force:
                messages.append({"role": "user", "content": force})
                continue
            return

        results = []
        used_todo = False
        for tool_block in tool_calls:
            blocked = trigger_hooks("PreToolUse", tool_block)
            # 注意权限回调若返回 False，这个条件不会拦截工具。
            if blocked:
                results.append({"type": "tool_result", "tool_use_id": tool_block.id, "content": str(blocked)})
                continue

            handler = TOOL_HANDLERS.get(tool_block.name)
            try:
                output = handler(**tool_block.input) if handler else f"Unknown: {tool_block.name}"
            except Exception as e:
                output = f"Error: {e}"

            trigger_hooks("PostToolUse", tool_block, output)

            # 这里仅按工具名记录是否调用过，即使上面捕获了更新异常也会计入。
            if tool_block.name == 'todo_write':
                used_todo = True

            results.append({"type": "tool_result", "tool_use_id": tool_block.id, "content": str(output)})

        # 一批工具算一轮，批次里出现过 todo_write 就清零。
        rounds_since_todo = 0 if used_todo else rounds_since_todo + 1

        # 连续三轮没有更新时给模型附加提醒，实际进度仍需模型调用 todo_write 回写。
        if rounds_since_todo >= 3:
            results.append({"type": "text", "text": "<reminder>Update your todos.</reminder>"})
            rounds_since_todo = 0

        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s05: TodoWrite - plan before execution")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    history = []
    while True:
        try:
            query = input("请输入您的问题>>").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ('q', 'quit', 'exit'):
            break
        trigger_hooks("UserPromptSubmit", query)
        history.append({"role": "user", "content": query})
        agent_loop(history)
        for block in history[-1]["content"]:
            if getattr(block, 'type', None) == 'text':
                print(block.text)

        print()
