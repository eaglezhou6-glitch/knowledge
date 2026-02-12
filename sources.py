"""
邮件与会议纪要数据源接口定义。由调用方实现具体数据获取，本模块仅定义类型与协议。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import List, Optional, Protocol


@dataclass
class EmailItem:
    """单封邮件条目。"""
    id: str
    body: str
    subject: Optional[str] = None
    sender: Optional[str] = None
    received_at: Optional[str] = None  # 便于展示，格式由实现方决定


@dataclass
class MeetingItem:
    """单条会议记录（纪要或口水稿）。"""
    id: str
    content: str
    title: Optional[str] = None
    held_at: Optional[str] = None  # 便于展示，格式由实现方决定


class DailyEmailSource(Protocol):
    """某用户某日收到的邮件来源。由调用方实现（如对接邮箱 API）。"""

    def get_emails(self, user_id: str, day: date) -> List[EmailItem]:
        """返回该用户在该日收到的邮件列表。"""
        ...


class DailyMeetingSource(Protocol):
    """某用户某日的会议记录来源。由调用方实现（如对接会议系统）。"""

    def get_meetings(self, user_id: str, day: date) -> List[MeetingItem]:
        """返回该用户在该日的会议记录列表。"""
        ...
