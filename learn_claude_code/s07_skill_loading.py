import os
import re
import subprocess
from pathlib import Path
from typing import List

import yaml
from anthropic import Anthropic
from anthropic.types import ToolParam
from dotenv import load_dotenv

load_dotenv(override=True)

WORKDIR = Path.cwd()
SKILLS_DIR = WORKDIR / "skills"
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

class SkillLoader:
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self.skills: dict[str, dict[str, str]] = {}
        self.scan()

    @staticmethod
    def parse_frontmatter(text: str) -> tuple[dict, str]:
        """
        把 SKILL.md 顶部的 YAML 配置和正文分离出来

        Args:
            text: 接收文件的完整文本

        Returns:
            tuple[dict, str]：返回一个二元组，第一项是元数据字典，第二项是正文字符串。
        """
        # 按行拆分，并保留换行符
        lines = text.splitlines(keepends=True) # keepends=True 表示保留每行末尾的换行符。
        # 检查第一行是不是开始标记
        if not lines or lines[0].rstrip("\r\n") != "---":
            return {}, text

        # 查找结束标记
        closing_index = next(
            (
                index for index, line in enumerate(lines[1:], start=1)
                if line.rstrip("\r\n") == "---"
            ),
            None,
        )

        if closing_index is None:
            return {}, text

        # 提取 YAML 文本
        frontmatter = "".join(lines[1:closing_index])

        # 提取正文
        body = "".join(lines[closing_index + 1:]).strip()

        try:
            # 将 YAML 转换成 Python 对象
            metadata = yaml.safe_load(frontmatter) or {}
        except yaml.YAMLError:
            metadata = {}
        # 确保元数据是字典
        if not isinstance(metadata, dict):
            metadata = {}
        return metadata, body

    def scan(self) -> None:
        # 重新扫描时先清空缓存，已从磁盘删除的技能不会继续出现在目录里。
        self.skills.clear()
        if not self.skills_dir.exists():
            return

        skills_root = self.skills_dir.resolve()
        # 只扫描技能根目录下一级子目录中的 SKILL.md，排序让加载顺序稳定。
        for manifest in sorted(self.skills_dir.glob("*/SKILL.md")):
            # 检查解析符号链接后的真实路径，避免从技能目录外加载文件。
            if (not manifest.is_file() or not manifest.resolve().is_relative_to(skills_root)):
                continue
            content = manifest.read_text(encoding="utf-8")
            metadata, body = self.parse_frontmatter(content)
            raw_name = metadata.get("name")
            name = raw_name.strip() if isinstance(raw_name, str) else ""
            # YAML 中没有可用的名称时，改用 SKILL.md 所在目录的名称。
            name = name or manifest.parent.name
            raw_description = metadata.get("description")
            description = (raw_description.strip() if isinstance(raw_description, str) else "")
            # 缺少描述时取正文第一行，再去掉标题标记并合并多余空白。
            description = description or body.split("\n", 1)[0]
            description = " ".join(str(description).lstrip("# ").split())
            # 用名称缓存整份原文。重名时，后扫描到的文件会覆盖前一份。
            self.skills[name] = {
                "name": name,
                "description": description,
                "content": content,
            }


    # 系统提示只列出名称和简介，模型据此判断当前任务需要哪项技能。
    def catalog(self) -> str:
        if not self.skills:
            return "(no skills found)"
        return "\n".join(
            f"- {skill['name']}: {skill['description']}"
            for skill in self.skills.values()
        )


    def load(self, name: str) -> str:
        # 按名称读取启动时缓存的内容，包含文件头和正文，修改磁盘文件后需要重新扫描。
        skill = self.skills.get(name)
        if skill:
            return skill["content"]
        available = ', '.join(self.skills) or 'none'
        return f"Error: Unknown skill: '{name}'. Available: {available}"


# 启动时就读取本地文件，按需加载指的是模型何时收到完整内容。
SKILL_LOADER = SkillLoader(SKILLS_DIR)


def build_system_prompt() -> str:
    return (
        f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
        "Use tools to solve tasks. "
        "Act, don't explain.\n\n"
        f"Skills available:\n{SKILL_LOADER.catalog()}\n\n"
        "Use load_skill to read the full instructions when a skill applies."
    )


SYSTEM = build_system_prompt()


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


def run_read(path: str, limit: int | None = None) -> str:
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


TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file":run_write,
    "edit_file":run_edit, "glob":run_glob, "load_skill":SKILL_LOADER.load,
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
        "name": "load_skill",
        "description": "Load the full SKILL.md content by skill name.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string"
                },
            },
            "required": ["name"],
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


def execute_tool(block) -> str:
    blocked = trigger_hooks("PreToolUse", block)
    if blocked:
        return str(blocked)

    handler = TOOL_HANDLERS.get(block.name)
    try:
        output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
    except Exception as e:
        output = f"Error: {e}"
    trigger_hooks("PostToolUse", block, output)
    return str(output)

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
            force = trigger_hooks("Stop", messages)
            if force:
                messages.append({"role": "user", "content": force})
                continue
            return

        results = []
        for tool_block in tool_calls:
            output = execute_tool(tool_block)
            results.append({"type": "tool_result", "tool_use_id": tool_block.id, "content": output})
        # 如果本轮调用了 load_skill，下一次模型请求就能从工具结果中读到完整操作说明。
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s07: Skill Loading - catalog first, full content on demand")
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