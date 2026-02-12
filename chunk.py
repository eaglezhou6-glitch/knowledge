"""
文档分块：将长文本按 token 上限切分，保证每块适合 32k 上下文的 LLM 单次请求。
"""
from __future__ import annotations

import re
from typing import List

# 默认单块最大 token，留余量给 prompt（约 32k - 4k = 28k）
DEFAULT_MAX_TOKENS = 28_000

# 无 tiktoken 时按字符粗算：约 4 字符 1 token（中文偏多时更保守）
CHARS_PER_TOKEN_ESTIMATE = 3


def _get_token_count(text: str) -> int:
    """估算文本 token 数。有 tiktoken 则用 cl100k_base，否则按字符估算。"""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return (len(text) + CHARS_PER_TOKEN_ESTIMATE - 1) // CHARS_PER_TOKEN_ESTIMATE


def chunk_by_tokens(
    content: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = 0,
) -> List[str]:
    """
    按 token 数将 content 切分为多块，每块不超过 max_tokens。

    :param content: 完整文档文本
    :param max_tokens: 单块最大 token 数
    :param overlap_tokens: 块间重叠 token 数（可选，减少边界截断）
    :return: 块列表，顺序与原文一致
    """
    if not content or not content.strip():
        return []

    total = _get_token_count(content)
    if total <= max_tokens:
        return [content.strip()]

    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(content)
    except Exception:
        # 无 tiktoken：按字符切，每块约 max_tokens * CHARS_PER_TOKEN_ESTIMATE 字符
        chunk_size = max_tokens * CHARS_PER_TOKEN_ESTIMATE
        overlap_chars = overlap_tokens * CHARS_PER_TOKEN_ESTIMATE
        chunks = []
        start = 0
        while start < len(content):
            end = min(start + chunk_size, len(content))
            if end < len(content) and overlap_chars > 0 and start > 0:
                start = max(0, start - overlap_chars)
            chunks.append(content[start:end].strip())
            start = end
        return [c for c in chunks if c]

    # 有 tiktoken：按 token 切
    chunks: List[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)
        chunks.append(chunk_text.strip())
        if overlap_tokens > 0 and end < len(tokens):
            start = end - overlap_tokens
        else:
            start = end
    return chunks


def chunk_by_paragraphs(
    content: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> List[str]:
    """
    优先按段落边界切分，使每块不超过 max_tokens。
    适合保留语义完整性的文档。
    """
    if not content or not content.strip():
        return []

    # 按双换行或单换行拆成段落
    paragraphs = re.split(r'\n\s*\n', content)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    if not paragraphs:
        return [content.strip()]

    chunks: List[str] = []
    current: List[str] = []
    current_tokens = 0

    for p in paragraphs:
        p_tokens = _get_token_count(p)
        if p_tokens > max_tokens:
            # 单段超长：先 flush 当前，再对该段做按 token 切
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_tokens = 0
            chunks.extend(chunk_by_tokens(p, max_tokens=max_tokens))
            continue
        if current_tokens + p_tokens <= max_tokens:
            current.append(p)
            current_tokens += p_tokens
        else:
            if current:
                chunks.append("\n\n".join(current))
            current = [p]
            current_tokens = p_tokens

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_document(
    content: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    prefer_paragraphs: bool = True,
) -> List[str]:
    """
    对外入口：对文档内容分块。

    :param content: 文档全文
    :param max_tokens: 单块最大 token
    :param prefer_paragraphs: True 时优先按段落切，False 时纯按 token 切
    :return: 文本块列表
    """
    if prefer_paragraphs:
        return chunk_by_paragraphs(content, max_tokens=max_tokens)
    return chunk_by_tokens(content, max_tokens=max_tokens)
