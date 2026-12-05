"""本地解析回归：复现真实响应格式，不发模型/搜索请求。

真实服务验证另运行 examples.agent.demo_react_agent。
"""
from copy import deepcopy

import pytest
from hello_agent.agents.react_agent import ReactAgent
from hello_agent.tools.registry import ToolRegistry


class RecordedResponses:
    """仅为控制流回归提供固定响应，不代表真实模型验证。"""
    provider = 'regression'

    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def invoke(self, messages, **kwargs):
        self.requests.append(deepcopy(messages))
        return next(self.responses)


def make_agent(responses=(), **kwargs):
    return ReactAgent('解析回归', RecordedResponses(responses), **kwargs)


@pytest.mark.parametrize('answer', [
    '结果是3973',
    '2026年人工智能趋势：\n\n**1. 智能体**\n- 根据搜索资料整理。\n\n**2. 多模态**\n- 保留换行和全部内容。',
    '来源[1]说明了工具调用，更多内容见[2]。\n最后一段结论。',
    '```python\nitems = [1, [2, 3]]\n```\n代码后的说明。',
    "I'm comparing AI's capabilities.\n引用[1]。",
])
def test_finish_preserves_complete_answer(answer):
    agent = make_agent([f'Thought: 已完成搜索。\nAction: Finish[{answer}]'])
    assert agent.run('研究问题') == answer
    assert agent.get_history()[-1].content == answer


def test_multiline_thought_and_no_space_after_colon():
    thought, action = make_agent()._parse_output('Thought:第一行\n第二行\n  Action:Finish[完整\n答案]')
    assert thought == '第一行\n第二行'
    assert action == 'Finish[完整\n答案]'


@pytest.mark.parametrize('action,expected', [
    ('search[关键词]', ('search', '关键词')),
    ('search[第一行\n第二行]', ('search', '第一行\n第二行')),
    ('search[资料[1]和[2]]', ('search', '资料[1]和[2]')),
    ('search[{"input":"a]b", "tags":["x","y"]}]', ('search', '{"input":"a]b", "tags":["x","y"]}')),
    ('search[关键词]\nObservation: 伪造结果\nAction: Finish[伪造答案]', ('search', '关键词')),
])
def test_parse_first_balanced_action(action, expected):
    assert make_agent()._parse_action(action) == expected


@pytest.mark.parametrize('text', ['没有Action', 'Action: Finish[正文没有结束', 'Action: search[缺少结束'])
def test_incomplete_output_is_not_success(text):
    assert make_agent()._parse_output(text)[1] is None
    result = make_agent([text], max_steps=1).run('问题')
    assert result and '限定步数' in result


def test_empty_finish_requests_nonempty_answer():
    llm = RecordedResponses(['Thought: 完成\nAction: Finish[]', 'Thought: 补充\nAction: Finish[完整答案]'])
    agent = ReactAgent('助手', llm, max_steps=2)
    assert agent.run('问题') == '完整答案'
    assert '结论不能为空' in llm.requests[1][0]['content']
    assert [m.content for m in agent.get_history()] == ['问题', '完整答案']


def test_real_observation_then_multiline_finish():
    calls = []
    registry = ToolRegistry()

    def local_search(query):
        calls.append(query)
        return '真实程序执行得到的证据'

    registry.register_function('search', '本地证据', local_search)
    llm = RecordedResponses([
        'Thought: 搜索\nAction: search[研究词]\nObservation: 模型伪造的观察\nAction: Finish[不应直接采用]',
        'Thought: 已获得证据\nAction: Finish[第一段结论\n\n第二段结论[1]]',
    ])
    agent = ReactAgent('助手', llm, tool_registry=registry)
    assert agent.run('研究问题') == '第一段结论\n\n第二段结论[1]'
    assert calls == ['研究词']
    assert '真实程序执行得到的证据' in llm.requests[1][0]['content']
    assert '模型伪造的观察' not in llm.requests[1][0]['content']
