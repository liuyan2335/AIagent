"""
对话历史数据库模块

基于 SQLite 实现对话记录的持久化存储，支持:
- 多会话 (Session) 管理：创建、切换、删除、重命名
- 消息自动存储：每条用户/AI 消息实时写入
- 历史检索：按会话、关键词、时间范围查询
- 导出功能：支持 JSON / Markdown 格式导出
- 统计信息：消息数、Token 估算等

数据库 Schema:
    sessions:
        id          TEXT PRIMARY KEY  -- UUID
        title       TEXT              -- 会话标题（自动提取首条用户消息）
        created_at  TEXT              -- 创建时间 (ISO 8601)
        updated_at  TEXT              -- 最后更新时间

    messages:
        id          INTEGER PRIMARY KEY AUTOINCREMENT
        session_id  TEXT              -- 外键 → sessions.id
        role        TEXT              -- "user" | "assistant" | "system"
        content     TEXT              -- 消息内容
        tool_calls  TEXT              -- JSON: 工具调用记录
        created_at  TEXT              -- 消息时间 (ISO 8601)
        FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
"""

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import settings

logger = logging.getLogger(__name__)


class ChatHistoryDB:
    """
    对话历史数据库

    使用 SQLite 持久化存储所有对话记录，支持:
    - CRUD 操作（创建、读取、更新、删除会话与消息）
    - 会话列表与搜索
    - 导出为 JSON / Markdown
    - 自动创建数据库和表

    使用示例:
        db = ChatHistoryDB()
        session_id = db.create_session("AI 助手对话")
        db.add_message(session_id, "user", "什么是机器学习?")
        db.add_message(session_id, "assistant", "机器学习是...")
        history = db.get_messages(session_id)
    """

    def __init__(self, db_path: Optional[str] = None):
        """
        初始化数据库连接

        Args:
            db_path: SQLite 数据库文件路径 (默认从配置读取)
        """
        self.db_path = Path(db_path or settings.CHAT_DB_PATH)

        # 确保目录存在
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

        logger.info(f"对话历史数据库初始化完成: {self.db_path}")

    # ============================================
    # 数据库连接管理
    # ============================================

    @property
    def conn(self) -> sqlite3.Connection:
        """获取数据库连接（延迟连接）"""
        if self._conn is None:
            self._conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,  # 允许多线程访问
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")       # WAL 模式提升并发
            self._conn.execute("PRAGMA foreign_keys=ON")        # 启用外键约束
            self._conn.execute("PRAGMA busy_timeout=5000")      # 5 秒忙等待超时
        return self._conn

    def _init_db(self):
        """初始化数据库 Schema"""
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id          TEXT PRIMARY KEY,
                title       TEXT NOT NULL DEFAULT '新对话',
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT NOT NULL,
                role        TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system', 'tool')),
                content     TEXT NOT NULL DEFAULT '',
                tool_calls  TEXT DEFAULT NULL,
                created_at  TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            -- 索引: 加速按会话查询消息
            CREATE INDEX IF NOT EXISTS idx_messages_session_id
                ON messages(session_id);

            -- 索引: 加速按时间排序
            CREATE INDEX IF NOT EXISTS idx_messages_created_at
                ON messages(created_at);

            -- 索引: 加速按角色过滤
            CREATE INDEX IF NOT EXISTS idx_messages_role
                ON messages(role);

            -- 索引: 会话最后更新时间排序
            CREATE INDEX IF NOT EXISTS idx_sessions_updated_at
                ON sessions(updated_at DESC);
        """)
        self.conn.commit()
        logger.debug("数据库 Schema 初始化/验证完成")

    def close(self):
        """关闭数据库连接"""
        if self._conn:
            self._conn.close()
            self._conn = None
            logger.debug("数据库连接已关闭")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    # ============================================
    # 会话管理
    # ============================================

    def create_session(self, title: Optional[str] = None) -> str:
        """
        创建新会话

        Args:
            title: 会话标题 (默认为 "新对话")

        Returns:
            新会话的 UUID
        """
        session_id = str(uuid.uuid4())
        now = self._now()

        self.conn.execute(
            "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (session_id, title or "新对话", now, now),
        )
        self.conn.commit()

        logger.info(f"新会话创建: {session_id} | 标题: {title or '新对话'}")
        return session_id

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        获取会话信息

        Args:
            session_id: 会话 ID

        Returns:
            会话信息字典，若不存在则返回 None
        """
        row = self.conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()

        return dict(row) if row else None

    def list_sessions(
        self,
        limit: int = 20,
        offset: int = 0,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        列出会话列表（按最后更新时间倒序）

        Args:
            limit: 返回数量限制
            offset: 偏移量
            search: 搜索关键词（匹配标题或消息内容）

        Returns:
            会话信息列表，包含消息数和最后消息预览
        """
        if search:
            rows = self.conn.execute(
                """
                SELECT DISTINCT s.*,
                    (SELECT COUNT(*) FROM messages WHERE session_id = s.id) AS message_count,
                    (SELECT content FROM messages WHERE session_id = s.id
                     ORDER BY created_at DESC LIMIT 1) AS last_message
                FROM sessions s
                LEFT JOIN messages m ON s.id = m.session_id
                WHERE s.title LIKE ? OR m.content LIKE ?
                ORDER BY s.updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (f"%{search}%", f"%{search}%", limit, offset),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT s.*,
                    (SELECT COUNT(*) FROM messages WHERE session_id = s.id) AS message_count,
                    (SELECT content FROM messages WHERE session_id = s.id
                     ORDER BY created_at DESC LIMIT 1) AS last_message
                FROM sessions s
                ORDER BY s.updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()

        results = []
        for row in rows:
            d = dict(row)
            # 截断最后消息预览
            if d.get("last_message"):
                d["last_message"] = d["last_message"][:100] + (
                    "..." if len(d["last_message"]) > 100 else ""
                )
            results.append(d)

        return results

    def update_session_title(self, session_id: str, title: str):
        """更新会话标题"""
        self.conn.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
            (title, self._now(), session_id),
        )
        self.conn.commit()

    def delete_session(self, session_id: str) -> bool:
        """
        删除会话及其所有消息

        Args:
            session_id: 会话 ID

        Returns:
            是否成功删除
        """
        cursor = self.conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        self.conn.commit()

        deleted = cursor.rowcount > 0
        if deleted:
            logger.info(f"会话已删除: {session_id}")
        return deleted

    def touch_session(self, session_id: str):
        """更新会话的最后活跃时间"""
        self.conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?",
            (self._now(), session_id),
        )
        self.conn.commit()

    # ============================================
    # 消息管理
    # ============================================

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        """
        添加一条消息

        Args:
            session_id: 所属会话 ID
            role: 角色 (user/assistant/system/tool)
            content: 消息内容
            tool_calls: 工具调用记录（可选）

        Returns:
            消息 ID (rowid)
        """
        now = self._now()
        tool_calls_json = json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None

        cursor = self.conn.execute(
            """INSERT INTO messages (session_id, role, content, tool_calls, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (session_id, role, content, tool_calls_json, now),
        )

        # 更新会话最后活跃时间
        self.touch_session(session_id)

        # 如果是第一条用户消息，自动设置会话标题
        if role == "user":
            row = self.conn.execute(
                "SELECT COUNT(*) as cnt FROM messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row and row["cnt"] == 1:
                title = content[:50] + ("..." if len(content) > 50 else "")
                self.update_session_title(session_id, title)

        self.conn.commit()
        logger.debug(f"消息已保存: {session_id} | {role} | {content[:50]}...")
        return cursor.lastrowid

    def get_messages(
        self,
        session_id: str,
        limit: Optional[int] = None,
        offset: int = 0,
        role: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        获取会话消息列表（按时间正序）

        Args:
            session_id: 会话 ID
            limit: 返回数量限制
            offset: 偏移量
            role: 按角色过滤

        Returns:
            消息列表
        """
        if role:
            rows = self.conn.execute(
                """SELECT * FROM messages
                   WHERE session_id = ? AND role = ?
                   ORDER BY created_at ASC
                   LIMIT ? OFFSET ?""",
                (session_id, role, limit or -1, offset),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """SELECT * FROM messages
                   WHERE session_id = ?
                   ORDER BY created_at ASC
                   LIMIT ? OFFSET ?""",
                (session_id, limit or -1, offset),
            ).fetchall()

        results = []
        for row in rows:
            d = dict(row)
            if d.get("tool_calls"):
                try:
                    d["tool_calls"] = json.loads(d["tool_calls"])
                except json.JSONDecodeError:
                    d["tool_calls"] = None
            results.append(d)

        return results

    def get_message_count(self, session_id: str) -> int:
        """获取会话的消息总数"""
        row = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return row["cnt"] if row else 0

    def get_recent_messages(
        self,
        session_id: str,
        k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        获取最近 k 条消息

        Args:
            session_id: 会话 ID
            k: 消息数量

        Returns:
            最近的 k 条消息（按时间正序）
        """
        rows = self.conn.execute(
            """SELECT * FROM (
                   SELECT * FROM messages
                   WHERE session_id = ?
                   ORDER BY created_at DESC
                   LIMIT ?
               ) ORDER BY created_at ASC""",
            (session_id, k),
        ).fetchall()

        results = []
        for row in rows:
            d = dict(row)
            if d.get("tool_calls"):
                try:
                    d["tool_calls"] = json.loads(d["tool_calls"])
                except json.JSONDecodeError:
                    d["tool_calls"] = None
            results.append(d)

        return results

    def search_messages(
        self,
        keyword: str,
        session_id: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        全文搜索消息内容

        Args:
            keyword: 搜索关键词
            session_id: 限定会话（None 则全局搜索）
            limit: 返回数量限制

        Returns:
            匹配的消息列表
        """
        if session_id:
            rows = self.conn.execute(
                """SELECT m.*, s.title as session_title
                   FROM messages m
                   JOIN sessions s ON m.session_id = s.id
                   WHERE m.session_id = ? AND m.content LIKE ?
                   ORDER BY m.created_at DESC
                   LIMIT ?""",
                (session_id, f"%{keyword}%", limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """SELECT m.*, s.title as session_title
                   FROM messages m
                   JOIN sessions s ON m.session_id = s.id
                   WHERE m.content LIKE ?
                   ORDER BY m.created_at DESC
                   LIMIT ?""",
                (f"%{keyword}%", limit),
            ).fetchall()

        return [dict(r) for r in rows]

    # ============================================
    # 导出功能
    # ============================================

    def export_session_json(self, session_id: str) -> str:
        """
        将会话导出为 JSON 字符串

        Args:
            session_id: 会话 ID

        Returns:
            格式化的 JSON 字符串
        """
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"会话不存在: {session_id}")

        messages = self.get_messages(session_id)

        export_data = {
            "export_info": {
                "version": "1.0",
                "exported_at": self._now(),
                "app": "AI Agent 智能助手",
            },
            "session": {
                "id": session["id"],
                "title": session["title"],
                "created_at": session["created_at"],
                "updated_at": session["updated_at"],
                "message_count": len(messages),
            },
            "messages": [
                {
                    "role": m["role"],
                    "content": m["content"],
                    "tool_calls": m.get("tool_calls"),
                    "created_at": m["created_at"],
                }
                for m in messages
            ],
        }

        return json.dumps(export_data, ensure_ascii=False, indent=2)

    def export_session_markdown(self, session_id: str) -> str:
        """
        将会话导出为 Markdown 格式（方便阅读和分享）

        Args:
            session_id: 会话 ID

        Returns:
            Markdown 格式字符串
        """
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"会话不存在: {session_id}")

        messages = self.get_messages(session_id)

        lines = [
            f"# {session['title']}",
            "",
            f"*会话 ID: `{session['id']}`*",
            f"*创建时间: {session['created_at']}*",
            f"*更新时间: {session['updated_at']}*",
            f"*消息数: {len(messages)} 条*",
            "",
            "---",
            "",
        ]

        for m in messages:
            role_emoji = {"user": "👤", "assistant": "🤖", "system": "⚙️", "tool": "🔧"}
            emoji = role_emoji.get(m["role"], "❓")
            time_str = m["created_at"][:19].replace("T", " ")

            lines.append(f"### {emoji} {m['role'].upper()} ({time_str})")
            lines.append("")
            lines.append(m["content"])
            lines.append("")

            if m.get("tool_calls"):
                lines.append("<details>")
                lines.append("<summary>🔧 工具调用详情</summary>")
                lines.append("")
                lines.append("```json")
                lines.append(json.dumps(m["tool_calls"], ensure_ascii=False, indent=2))
                lines.append("```")
                lines.append("</details>")
                lines.append("")

        return "\n".join(lines)

    def export_session_to_file(
        self,
        session_id: str,
        output_path: str,
        format: str = "json",
    ):
        """
        将会话导出到文件

        Args:
            session_id: 会话 ID
            output_path: 输出文件路径
            format: 导出格式 ("json" | "markdown")
        """
        if format == "json":
            content = self.export_session_json(session_id)
        elif format == "markdown":
            content = self.export_session_markdown(session_id)
        else:
            raise ValueError(f"不支持的导出格式: {format}，可选: json, markdown")

        output = Path(output_path)
        output.write_text(content, encoding="utf-8")

        logger.info(f"会话已导出: {output} ({len(content)} 字符)")

    # ============================================
    # 导入功能
    # ============================================

    def import_from_messages(
        self,
        messages: List[Dict[str, str]],
        title: Optional[str] = None,
    ) -> str:
        """
        从消息列表批量导入（用于从 MemoryManager 迁移）

        Args:
            messages: [{"role": "user/assistant", "content": "..."}]
            title: 会话标题

        Returns:
            新会话 ID
        """
        session_id = self.create_session(title=title)

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            self.add_message(session_id, role, content)

        logger.info(f"批量导入完成: {session_id} ({len(messages)} 条消息)")
        return session_id

    # ============================================
    # 统计信息
    # ============================================

    def get_stats(self) -> Dict[str, Any]:
        """获取数据库整体统计信息"""
        session_count = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM sessions"
        ).fetchone()["cnt"]

        message_count = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM messages"
        ).fetchone()["cnt"]

        total_chars = self.conn.execute(
            "SELECT COALESCE(SUM(LENGTH(content)), 0) as total FROM messages"
        ).fetchone()["total"]

        db_size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0

        return {
            "session_count": session_count,
            "message_count": message_count,
            "total_chars": total_chars,
            "estimated_tokens": total_chars // 2,  # 粗略估计
            "db_size_mb": round(db_size_bytes / (1024 * 1024), 2),
            "db_path": str(self.db_path),
        }

    # ============================================
    # 工具方法
    # ============================================

    @staticmethod
    def _now() -> str:
        """获取当前 UTC 时间 (ISO 8601 格式)"""
        return datetime.now(timezone.utc).isoformat()

    def vacuum(self):
        """压缩数据库文件（回收删除空间）"""
        self.conn.execute("VACUUM")
        logger.info("数据库 VACUUM 完成")


__all__ = ["ChatHistoryDB"]
