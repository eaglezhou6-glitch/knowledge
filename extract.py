"""
从文档（或文本块）中抽取知识点，依赖 32k 上下文 LLM，输出结构化列表。
"""
from __future__ import annotations

import json
import re
from typing import List, Optional, Callable, Awaitable

# 默认每块最多抽取的知识点条数，控制输出长度
DEFAULT_MAX_POINTS_PER_CHUNK = 15

SYSTEM_PROMPT = """你是一个知识抽取助手。从用户给出的文档内容中，提炼出该段内容涉及的主要知识点。
每条知识点用简短名词或短语表示，便于作为标签或目录。不要解释、不要重复、不要包含无关内容。"""

USER_PROMPT_TEMPLATE = """请从以下文档内容中抽取主要知识点，以 JSON 数组形式返回，字段名为 "knowledge_points"，例如：
{"knowledge_points": ["知识点1", "知识点2", ...]}

要求：
- 每条知识点一句话概括，长度控制在 20 字以内；
- 最多抽取 {max_points} 条；
- 只输出合法 JSON，不要输出其他文字。

文档内容：
---
{content}
---"""


def _parse_knowledge_points(raw: str) -> List[str]:
    """从 LLM 返回文本中解析出 knowledge_points 列表。"""
    raw = raw.strip()
    # 尝试取 JSON 对象（兼容被 markdown 包裹的情况）
    m = re.search(r'\{[^{}]*"knowledge_points"\s*:\s*\[.*?\]\s*\}', raw, re.DOTALL)
    if m:
        raw = m.group(0)
    try:
        data = json.loads(raw)
        points = data.get("knowledge_points")
        if isinstance(points, list):
            return [str(p).strip() for p in points if p and str(p).strip()]
    except json.JSONDecodeError:
        # 兜底：按行或按逗号拆
        for sep in ("\n", "；", ";"):
            if sep in raw:
                parts = [p.strip().strip('"').strip("'") for p in raw.split(sep) if p.strip()]
                if parts:
                    return parts[:DEFAULT_MAX_POINTS_PER_CHUNK]
    return []


def build_extract_prompt(
    content: str,
    max_points: int = DEFAULT_MAX_POINTS_PER_CHUNK,
) -> tuple[str, str]:
    """构建系统提示与用户提示。返回 (system_prompt, user_prompt)。"""
    user_prompt = USER_PROMPT_TEMPLATE.format(
        max_points=max_points,
        content=content,
    )
    return SYSTEM_PROMPT, user_prompt


async def extract_knowledge_points_from_chunk(
    chunk_text: str,
    llm_call: Callable[[str, str], Awaitable[str]],
    max_points: int = DEFAULT_MAX_POINTS_PER_CHUNK,
) -> List[str]:
    """
    对单个文本块调用 LLM 抽取知识点。

    :param chunk_text: 一块文档内容
    :param llm_call: 异步函数 (system_prompt, user_prompt) -> response_text
    :param max_points: 该块最多返回的知识点条数
    :return: 知识点字符串列表
    """
    if not chunk_text or not chunk_text.strip():
        return []
    system, user = build_extract_prompt(chunk_text, max_points=max_points)
    # 将 system 与 user 合并为单次请求内容（若 API 只接受单 prompt 可在此合并）
    full_user = f"{system}\n\n{user}" if llm_call.__doc__ and "single" in llm_call.__doc__ else user
    response = await llm_call(system, user)
    return _parse_knowledge_points(response)


async def extract_knowledge_points_from_document(
    chunks: List[str],
    llm_call: Callable[[str, str], Awaitable[str]],
    max_points_per_chunk: int = DEFAULT_MAX_POINTS_PER_CHUNK,
) -> List[str]:
    """
    对多块文档逐块抽取后合并、去重，得到该文档的知识点列表。

    :param chunks: 由 chunk.chunk_document 得到的块列表
    :param llm_call: 同上
    :param max_points_per_chunk: 每块最多条数
    :return: 该文档的去重知识点列表
    """
    if not chunks:
        return []
    all_points: List[str] = []
    for c in chunks:
        points = await extract_knowledge_points_from_chunk(
            c, llm_call, max_points=max_points_per_chunk
        )
        all_points.extend(points)
    return _deduplicate_points(all_points)


def _deduplicate_points(points: List[str]) -> List[str]:
    """简单去重：归一化后按出现顺序保留。"""
    seen: set[str] = set()
    result: List[str] = []
    for p in points:
        key = _normalize_point(p)
        if key and key not in seen:
            seen.add(key)
            result.append(p)
    return result


def normalize_point(s: str) -> str:
    """归一化用于去重的 key（公开，供 aggregate 等使用）。"""
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _normalize_point(s: str) -> str:
    return normalize_point(s)


# --- 同步版本（用于无 async 环境或单块测试）---

def extract_knowledge_points_from_chunk_sync(
    chunk_text: str,
    llm_call_sync: Callable[[str, str], str],
    max_points: int = DEFAULT_MAX_POINTS_PER_CHUNK,
) -> List[str]:
    """同步版：单块抽取。llm_call_sync(system_prompt, user_prompt) -> response_text。"""
    if not chunk_text or not chunk_text.strip():
        return []
    system, user = build_extract_prompt(chunk_text, max_points=max_points)
    response = llm_call_sync(system, user)
    return _parse_knowledge_points(response)
