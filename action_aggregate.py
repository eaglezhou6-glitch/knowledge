"""
待办事项按用户聚合与相似合并：对 task 去重、子串合并、相似度合并，并保留更完整的 assignee/deadline。
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from collections import defaultdict
from typing import List, Dict, Any

from extract import normalize_point
from action_items import ActionItem


def _task_key(item: ActionItem) -> str:
    """用于去重与相似比较的 task 归一化。"""
    t = item.get("task") or ""
    return normalize_point(t)


def _merge_two_items(a: ActionItem, b: ActionItem) -> ActionItem:
    """合并两条待办：保留更长的 task，assignee/deadline 取首个非空。"""
    task_a = (a.get("task") or "").strip()
    task_b = (b.get("task") or "").strip()
    task = task_b if len(task_b) > len(task_a) else task_a
    assignee = a.get("assignee") or b.get("assignee")
    deadline = a.get("deadline") or b.get("deadline")
    source = a.get("source") or b.get("source")
    source_id = a.get("source_id") or b.get("source_id")
    out: ActionItem = {"task": task}
    if assignee is not None:
        out["assignee"] = assignee
    if deadline is not None:
        out["deadline"] = deadline
    if source is not None:
        out["source"] = source
    if source_id is not None:
        out["source_id"] = source_id
    return out


def _deduplicate_action_items(items: List[ActionItem]) -> List[ActionItem]:
    """按 task 归一化精确去重，保留首次出现的项。"""
    seen: set[str] = set()
    result: List[ActionItem] = []
    for item in items:
        key = _task_key(item)
        if key and key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _merge_action_items_substrings(items: List[ActionItem]) -> List[ActionItem]:
    """若两条的 task 互为子串，合并为一条（保留更长 task，信息取并）。"""
    if len(items) <= 1:
        return items
    by_len = sorted(items, key=lambda x: (-len((x.get("task") or "")), x.get("task") or ""))
    kept: List[ActionItem] = []
    for item in by_len:
        key = _task_key(item)
        if not key:
            continue
        merged_into = None
        for k in kept:
            kkey = _task_key(k)
            if key != kkey and (key in kkey or kkey in key):
                merged_into = _merge_two_items(k, item)
                # 用合并结果替换 k
                kept = [merged_into if _task_key(x) == kkey else x for x in kept]
                break
        if merged_into is None:
            kept.append(item)
    return kept


def _merge_action_items_by_similarity(
    items: List[ActionItem],
    threshold: float,
) -> List[ActionItem]:
    """按 task 相似度合并：相似度 >= threshold 的合并为一条。"""
    if len(items) <= 1 or threshold <= 0:
        return items
    result: List[ActionItem] = []
    for item in items:
        key = _task_key(item)
        if not key:
            continue
        found = False
        for i, r in enumerate(result):
            rkey = _task_key(r)
            if SequenceMatcher(None, key, rkey).ratio() >= threshold:
                result[i] = _merge_two_items(r, item)
                found = True
                break
        if not found:
            result.append(item)
    return result


def merge_similar_action_items(
    items: List[ActionItem],
    *,
    similarity_threshold: float = 0.85,
    merge_substrings: bool = True,
) -> List[ActionItem]:
    """
    相似待办合并：先精确去重，再按 task 包含关系合并，再按相似度阈值合并。
    合并时保留更长的 task 描述，assignee/deadline 取首个非空。
    """
    if not items:
        return []
    merged = _deduplicate_action_items(items)
    if merge_substrings:
        merged = _merge_action_items_substrings(merged)
    if similarity_threshold > 0:
        merged = _merge_action_items_by_similarity(merged, similarity_threshold)
    return merged


def aggregate_action_items_by_user(
    user_items: List[tuple[Any, List[ActionItem]]],
    *,
    sort_by_task: bool = True,
    merge_similar: bool = True,
    similarity_threshold: float = 0.85,
) -> Dict[Any, List[ActionItem]]:
    """
    按用户聚合待办列表，并对每个用户做相似合并。

    :param user_items: [(user_id, [ActionItem, ...]), ...]
    :param sort_by_task: 是否按 task 字符串排序
    :param merge_similar: 是否合并相似待办
    :param similarity_threshold: 相似度阈值
    :return: { user_id: [ActionItem, ...] }
    """
    per_user: Dict[Any, List[ActionItem]] = defaultdict(list)
    for user_id, items in user_items:
        if items:
            per_user[user_id].extend(items)

    out: Dict[Any, List[ActionItem]] = {}
    for user_id, items in per_user.items():
        if merge_similar:
            merged = merge_similar_action_items(
                items,
                similarity_threshold=similarity_threshold,
                merge_substrings=True,
            )
        else:
            merged = _deduplicate_action_items(items)
        if sort_by_task:
            merged = sorted(merged, key=lambda x: (_task_key(x), x.get("task") or ""))
        out[user_id] = merged
    return out
