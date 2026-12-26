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
    "Use tools to solve tasks. Do not ask for approval yourself."
    "For destructive operations, still request the tool call; "
    "the harness will approve or deny before execution."
)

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
        lines = (WORKDIR / path).resolve().read_text(encoding="utf-8").splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    try:
        fp = (WORKDIR / path).resolve()
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"

def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        fp = (WORKDIR / path).resolve()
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


TOOL_HANDLERS = {"bash": run_bash, "read_file": run_read,
    "write_file":run_write, "edit_file":run_edit, "glob":run_glob}


# 三个门禁:
# 门禁1: 禁用危险操作, 无需用户审批
DENY_LIST = ['rm -rf /', 'sudo', 'shutdown', 'reboot', 'mkfs', 'dd if=', '> /dev/sda']

def check_deny_list(command: str) -> str | None:
    # 这里按原字符串做子串匹配，命中就返回原因，未命中才继续检查审批规则。
    for pattern in DENY_LIST:
        if pattern in command:
            return f"Blocked: '{pattern}' is on the deny list"
    return None

# 门禁2: 工具规则校验, 命中校验则需用户审批
# 正则还会检查命令分隔符后面的 rm 或 del，避免只判断整行开头。
DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)

def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))

# 每条规则用 tools 限定工具范围，用 check 检查本次参数，message 供用户审批时参考。
PERMISSION_RULES = [
    {
        "tools": ["read_file", "write_file", "edit_file"],
        "check": lambda args: not (WORKDIR / args.get("path", "")).resolve().is_relative_to(WORKDIR),
        "message": "Writing outside workspace"
    },
    {
        "tools": ["bash"],
        "check": lambda args: contains_destructive_command(args.get("command", "")) or
            any(kw in args.get("command", "") for kw in ["rm ", "> /etc/", "chmod 777"]),
        "message": "Potentially destructive command"
    }
]

def check_rules(tool_name: str, args: dict) -> str | None:
    # 只返回第一条命中的规则，因此多条规则适用时，排列顺序决定用户看到的理由。
    for rule in PERMISSION_RULES:
        if tool_name in rule["tools"] and rule["check"](args):
            return rule["message"]
    return None


# 门禁3: 用户审批
def ask_user(tool_name: str, args: dict, reason: str) -> str:
    print(f"    [permission] {reason}: ")
    print(f"    TOOL: {tool_name}({args})")
    choice = input("    Allow?[y/N] ").strip().lower()
    # 只有明确输入 y 或 yes 才通过，直接回车默认拒绝。
    return "allow" if choice.lower() in ("y", "yes") else "deny"

def check_permission(block) -> bool:
    # 如果是bash工具, 判断是否是禁止执行的指令
    if block.name == 'bash':
        reason = check_deny_list(block.input.get("command", ""))
        if reason:
            print(f"    {reason}")
            # 直接拒绝的命令到这里就结束检查，不会再询问用户。
            return False

    # 工具规则校验
    reason = check_rules(block.name, block.input)
    if reason:
        # 用户审批
        decision = ask_user(block.name, block.input, reason)
        if decision == 'deny':
            return False
    # 允许进入工具函数。文件工具仍会在 safe_path 中检查实际路径。
    return True


def agent_loop(messages: list):
    while True:
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages, tools=TOOLS, max_tokens=8000
        )
        messages.append({"role": "assistant", "content": response.content})

        tool_calls = [
            block for block in response.content if block.type == 'tool_use'
        ]
        if not tool_calls:
            return

        results = []
        # 一条回复里的多个调用分别审批，批准其中一个不会自动批准其他调用。
        for tool_block in tool_calls:
            print(f"    > {tool_block.name}")
            if not check_permission(tool_block):
                # 拒绝也要回传对应 ID 的结果。下面的 continue 只跳过本次调用。
                results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_block.id,
                    "content": "Permission denied."
                })
                continue

            # 通过检查后才会调用本地函数，模型可以根据拒绝或执行结果调整下一步。
            handler = TOOL_HANDLERS.get(tool_block.name)
            output = handler(**tool_block.input) if handler else f"Unknown tool: {tool_block.name}"
            print(f"> {tool_block.name}: {output[:200]}")
            results.append({
                "type": "tool_result",
                "tool_use_id": tool_block.id,
                "content": output,
            })
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s03: Permission")
    print("Enter a question, press Enter to send. Type q to quit.\n")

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
