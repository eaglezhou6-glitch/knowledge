"""
按用户聚合多文档的知识点：合并、去重（含相似合并），得到每个用户对应的知识点列表。
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from collections import defaultdict
from typing import List, Dict, Any, Optional

from extract import normalize_point


def _deduplicate_points(points: List[str]) -> List[str]:
    """按首次出现顺序去重（归一化 key）。"""
    seen: set[str] = set()
    result: List[str] = []
    for p in points:
        key = normalize_point(p)
        if key and key not in seen:
            seen.add(key)
            result.append(p)
    return result


def _merge_substrings(points: List[str]) -> List[str]:
    """合并包含关系的知识点：若 A 是 B 的子串或反之，只保留更长（更具体）的一条。"""
    if len(points) <= 1:
        return points
    # 按长度降序，优先保留更长的
    by_len = sorted(points, key=lambda s: (-len(s), s))
    kept: List[str] = []
    for p in by_len:
        np = normalize_point(p)
        if not np:
            continue
        # 若当前已是某条已保留内容的子串，则跳过（被合并）
        if any(np != normalize_point(k) and np in normalize_point(k) for k in kept):
            continue
        kept.append(p)
    return kept


def _merge_by_similarity(
    points: List[str],
    threshold: float,
) -> List[str]:
    """按字符串相似度合并：相似度 >= threshold 的只保留一条（保留先出现的代表）。"""
    if len(points) <= 1 or threshold <= 0:
        return points
    result: List[str] = []
    for p in points:
        np = normalize_point(p)
        if not np:
            continue
        found = False
        for r in result:
            if SequenceMatcher(None, np, normalize_point(r)).ratio() >= threshold:
                found = True
                break
        if not found:
            result.append(p)
    return result


def merge_similar_points(
    points: List[str],
    *,
    similarity_threshold: float = 0.85,
    merge_substrings: bool = True,
) -> List[str]:
    """
    相似知识点合并：先精确去重，再按包含关系合并，再按相似度阈值合并。

    :param points: 原始知识点列表
    :param similarity_threshold: 相似度阈值，0 表示不做相似度合并
    :param merge_substrings: 是否合并互为子串的项（如「梯度下降」与「梯度下降法」）
    :return: 合并后的列表，顺序不保证
    """
    if not points:
        return []
    merged = _deduplicate_points(points)
    if merge_substrings:
        merged = _merge_substrings(merged)
    if similarity_threshold > 0:
        merged = _merge_by_similarity(merged, similarity_threshold)
    return merged


def aggregate_by_user(
    doc_results: List[tuple[Any, Any, List[str]]],
    *,
    sort: bool = True,
    merge_similar: bool = True,
    similarity_threshold: float = 0.85,
) -> Dict[Any, List[str]]:
    """
    将「每文档一条」的抽取结果按 user 聚合为「每用户一个知识点列表」。

    :param doc_results: 列表项为 (user_id, doc_id, knowledge_points)
    :param sort: 是否对每个用户的知识点列表排序（按字符串）
    :param merge_similar: 是否合并相似知识点（包含关系 + 相似度阈值）
    :param similarity_threshold: 相似度阈值，仅当 merge_similar 为 True 时生效
    :return: { user_id: [知识点1, 知识点2, ...] }，已去重并可选相似合并
    """
    per_user: Dict[Any, List[str]] = defaultdict(list)
    for user_id, _doc_id, points in doc_results:
        if points:
            per_user[user_id].extend(points)

    out: Dict[Any, List[str]] = {}
    for user_id, points in per_user.items():
        if merge_similar:
            merged = merge_similar_points(
                points,
                similarity_threshold=similarity_threshold,
                merge_substrings=True,
            )
        else:
            merged = _deduplicate_points(points)
        if sort:
            merged = sorted(merged, key=lambda s: (normalize_point(s), s))
        out[user_id] = merged
    return out


def aggregate_by_user_from_dict(
    doc_results: Dict[tuple[Any, Any], List[str]],
    *,
    sort: bool = True,
    merge_similar: bool = True,
    similarity_threshold: float = 0.85,
) -> Dict[Any, List[str]]:
    """
    输入为 (user_id, doc_id) -> knowledge_points 的字典时，按用户聚合。

    :param doc_results: {(user_id, doc_id): [知识点, ...]}
    :param sort: 是否对每个用户的知识点列表排序
    :param merge_similar: 是否合并相似知识点
    :param similarity_threshold: 相似度阈值
    :return: { user_id: [知识点1, 知识点2, ...] }
    """
    flat: List[tuple[Any, Any, List[str]]] = [
        (uid, did, pts) for (uid, did), pts in doc_results.items()
    ]
    return aggregate_by_user(
        flat,
        sort=sort,
        merge_similar=merge_similar,
        similarity_threshold=similarity_threshold,
    )


def format_user_digest(
    user_id: Any,
    knowledge_points: List[str],
    *,
    max_display: Optional[int] = 50,
    sep: str = "、",
) -> str:
    """
    将某用户的知识点列表格式化为可推送的摘要文本。

    :param user_id: 用户标识（仅用于占位或标题）
    :param knowledge_points: 该用户聚合后的知识点列表
    :param max_display: 最多展示条数，超出用「等 N 条」概括；None 表示全部
    :param sep: 条之间的分隔符
    :return: 一段可读文本
    """
    if not knowledge_points:
        return "昨日新增文档未抽取到知识点。"
    total = len(knowledge_points)
    if max_display is not None and total > max_display:
        show = knowledge_points[:max_display]
        suffix = f"等共 {total} 条知识点"
    else:
        show = knowledge_points
        suffix = ""
    text = sep.join(show)
    if suffix:
        text = text + suffix
    return text
