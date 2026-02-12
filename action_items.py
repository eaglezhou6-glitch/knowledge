"""
从邮件或会议纪要/口水稿中抽取关键待办事项，输出结构化列表（任务、负责人、截止时间、来源）。
"""
from __future__ import annotations

import json
import re
from typing import List, Callable, Awaitable, Literal, TypedDict

from chunk import chunk_document

ContentType = Literal["email", "meeting"]

# 单块最多抽取的待办条数
DEFAULT_MAX_ITEMS_PER_CHUNK = 20


class ActionItem(TypedDict, total=False):
    """单条待办结构。"""
    task: str
    assignee: str | None
    deadline: str | None
    source: ContentType
    source_id: str | None


SYSTEM_PROMPT = """你是一个待办事项抽取助手。从用户给出的邮件或会议内容中，提炼出明确或隐含的待办、行动项、需要跟进的事项。
只输出结构化的 JSON，不要解释或重复内容。"""

USER_PROMPT_EMAIL = """请从以下邮件内容中抽取关键待办事项，以 JSON 格式返回。

要求：
- 字段名为 "action_items"，值为数组；
- 每项为对象，包含： "task"（必填，任务描述）、"assignee"（选填，负责人/责任人）、"deadline"（选填，截止时间或时间描述）；
- 最多抽取 {max_items} 条；
- 只输出合法 JSON，不要输出其他文字。

邮件内容：
---
{content}
---"""

USER_PROMPT_MEETING = """请从以下会议纪要/会议记录中抽取关键待办事项，以 JSON 格式返回。

要求：
- 字段名为 "action_items"，值为数组；
- 每项为对象，包含： "task"（必填，任务描述）、"assignee"（选填，负责人/责任人）、"deadline"（选填，截止时间或时间描述）；
- 最多抽取 {max_items} 条；
- 只输出合法 JSON，不要输出其他文字。

会议内容：
---
{content}
---"""


def _extract_action_items_array(raw: str) -> str | None:
    """从文本中截取 action_items 对应的 JSON 数组部分，支持嵌套结构。"""
    idx = raw.find("action_items")
    if idx < 0:
        return None
    idx = raw.find("[", idx)
    if idx < 0:
        return None
    start = idx
    depth = 0
    for i in range(start, len(raw)):
        if raw[i] == "[":
            depth += 1
        elif raw[i] == "]":
            depth -= 1
            if depth == 0:
                return raw[start : i + 1]
    return None


def _parse_action_items(raw: str) -> List[ActionItem]:
    """从 LLM 返回文本中解析出 action_items 列表（不含 source/source_id）。"""
    raw = raw.strip()
    # 先尝试整体解析
    try:
        data = json.loads(raw)
        items = data.get("action_items")
        if isinstance(items, list):
            return _items_from_list(items)
    except json.JSONDecodeError:
        pass
    # 再尝试只解析 action_items 数组（兼容被 markdown 包裹等）
    arr_str = _extract_action_items_array(raw)
    if arr_str:
        try:
            items = json.loads(arr_str)
            if isinstance(items, list):
                return _items_from_list(items)
        except json.JSONDecodeError:
            pass
    return []


def _items_from_list(items: list) -> List[ActionItem]:
    """从已解析的 list 转为 ActionItem 列表。"""
    result: List[ActionItem] = []
    for x in items:
        if not isinstance(x, dict):
            continue
        task = x.get("task")
        if not task or not str(task).strip():
            continue
        result.append({
            "task": str(task).strip(),
            "assignee": x.get("assignee") if x.get("assignee") is not None else None,
            "deadline": x.get("deadline") if x.get("deadline") is not None else None,
        })
    return result


def build_action_prompt(
    content: str,
    content_type: ContentType,
    max_items: int = DEFAULT_MAX_ITEMS_PER_CHUNK,
) -> tuple[str, str]:
    """构建系统提示与用户提示。返回 (system_prompt, user_prompt)。"""
    template = USER_PROMPT_EMAIL if content_type == "email" else USER_PROMPT_MEETING
    user_prompt = template.format(max_items=max_items, content=content)
    return SYSTEM_PROMPT, user_prompt


async def extract_action_items_from_chunk(
    chunk_text: str,
    content_type: ContentType,
    llm_call: Callable[[str, str], Awaitable[str]],
    max_items: int = DEFAULT_MAX_ITEMS_PER_CHUNK,
) -> List[ActionItem]:
    """
    对单块文本调用 LLM 抽取待办，返回不含 source/source_id 的列表（由上层统一打标）。
    """
    if not chunk_text or not chunk_text.strip():
        return []
    system, user = build_action_prompt(chunk_text, content_type=content_type, max_items=max_items)
    response = await llm_call(system, user)
    return _parse_action_items(response)


def _add_source(
    items: List[ActionItem],
    source: ContentType,
    source_id: str | None,
) -> List[ActionItem]:
    """为每条待办加上 source 与 source_id。"""
    return [
        {**item, "source": source, "source_id": source_id}
        for item in items
    ]


async def extract_action_items_from_content(
    content: str,
    content_type: ContentType,
    source_id: str | None,
    llm_call: Callable[[str, str], Awaitable[str]],
    max_items_per_chunk: int = DEFAULT_MAX_ITEMS_PER_CHUNK,
) -> List[ActionItem]:
    """
    对整段内容（邮件正文或会议全文）分块抽取后合并，并打上 source、source_id。

    :param content: 邮件 body 或会议 content
    :param content_type: "email" 或 "meeting"
    :param source_id: 该邮件/会议的唯一 id
    :param llm_call: 异步 (system_prompt, user_prompt) -> response_text
    :param max_items_per_chunk: 每块最多抽取条数
    :return: 该条内容对应的待办列表，每条含 source、source_id
    """
    if not content or not content.strip():
        return []
    chunks = chunk_document(content, prefer_paragraphs=True)
    all_items: List[ActionItem] = []
    for chunk in chunks:
        items = await extract_action_items_from_chunk(
            chunk,
            content_type=content_type,
            llm_call=llm_call,
            max_items=max_items_per_chunk,
        )
        all_items.extend(items)
    return _add_source(all_items, source=content_type, source_id=source_id)
