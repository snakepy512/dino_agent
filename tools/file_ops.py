"""安全的文件操作工具。"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

class FileOps:
    """安全的文件操作工具。"""

    def __init__(
        self,
        allowed_roots: list[str] | None = None,
        max_read_bytes: int = 2 * 1024 * 1024,
        max_write_bytes: int = 2 * 1024 * 1024,
        max_list_items: int = 1000,
    ) -> None:
        configured_roots = allowed_roots or [
            os.getenv("DINO_AGENT_WORKSPACE", str(Path.cwd()))
        ]
        if configured_roots:
            self.allowed_roots = [Path(r).expanduser().resolve() for r in configured_roots]
        else:
            self.allowed_roots = [Path.cwd().resolve()]
        self.max_read_bytes = max_read_bytes
        self.max_write_bytes = max_write_bytes
        self.max_list_items = max_list_items

    def _sanitize_path(self, path_str: str) -> Path:
        """清理并验证路径。"""
        if not path_str or len(path_str) > 4096:
            raise ValueError("路径无效或过长")
        path = Path(path_str).expanduser().resolve()

        # 检查是否在允许的根目录下
        for root in self.allowed_roots:
            if path == root or str(path).startswith(str(root) + os.sep):
                return path

        raise PermissionError(f"路径不在允许范围内: {path_str}")

    def read_file(self, path: str, encoding: str = "utf-8") -> str:
        """读取文件内容。

        Args:
            path: 文件路径
            encoding: 文件编码

        Returns:
            文件内容字符串
        """
        try:
            safe_path = self._sanitize_path(path)
            if not safe_path.exists():
                raise FileNotFoundError(f"文件不存在: {path}")
            if not safe_path.is_file():
                raise ValueError(f"不是文件: {path}")
            if safe_path.stat().st_size > self.max_read_bytes:
                raise ValueError(f"文件超过读取限制 ({self.max_read_bytes} bytes)")
            return safe_path.read_text(encoding=encoding)
        except PermissionError:
            raise
        except Exception as e:
            logger.error("Read file error: %s", e)
            raise

    def write_file(self, path: str, content: str, encoding: str = "utf-8") -> str:
        """写入文件内容。

        Args:
            path: 文件路径
            content: 要写入的内容
            encoding: 文件编码

        Returns:
            写入的文件路径
        """
        try:
            safe_path = self._sanitize_path(path)
            if len(content.encode(encoding)) > self.max_write_bytes:
                raise ValueError(f"文件超过写入限制 ({self.max_write_bytes} bytes)")
            safe_path.parent.mkdir(parents=True, exist_ok=True)
            safe_path.write_text(content, encoding=encoding)
            return str(safe_path)
        except PermissionError:
            raise
        except Exception as e:
            logger.error("Write file error: %s", e)
            raise

    def list_directory(self, path: str, recursive: bool = False) -> list[dict[str, Any]]:
        """列出目录内容。

        Args:
            path: 目录路径
            recursive: 是否递归列出

        Returns:
            文件和目录信息列表
        """
        try:
            safe_path = self._sanitize_path(path)
            if not safe_path.exists():
                raise FileNotFoundError(f"目录不存在: {path}")
            if not safe_path.is_dir():
                raise ValueError(f"不是目录: {path}")

            results = []
            if recursive:
                for item in safe_path.rglob("*"):
                    results.append(self._get_item_info(item))
                    if len(results) >= self.max_list_items:
                        break
            else:
                for item in safe_path.iterdir():
                    results.append(self._get_item_info(item))
                    if len(results) >= self.max_list_items:
                        break

            return results
        except PermissionError:
            raise
        except Exception as e:
            logger.error("List directory error: %s", e)
            raise

    def copy_file(self, src: str, dst: str) -> str:
        """复制文件。

        Args:
            src: 源文件路径
            dst: 目标文件路径

        Returns:
            目标文件路径
        """
        try:
            safe_src = self._sanitize_path(src)
            safe_dst = self._sanitize_path(dst)

            if not safe_src.exists():
                raise FileNotFoundError(f"源文件不存在: {src}")

            safe_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(safe_src, safe_dst)
            return str(safe_dst)
        except PermissionError:
            raise
        except Exception as e:
            logger.error("Copy file error: %s", e)
            raise

    def delete_file(self, path: str) -> bool:
        """删除文件或空目录。

        Args:
            path: 文件/目录路径

        Returns:
            是否成功删除
        """
        try:
            safe_path = self._sanitize_path(path)
            if safe_path.is_dir():
                shutil.rmtree(safe_path)
            else:
                safe_path.unlink()
            return True
        except PermissionError:
            raise
        except Exception as e:
            logger.error("Delete error: %s", e)
            return False

    @staticmethod
    def _get_item_info(path: Path) -> dict[str, Any]:
        """获取文件/目录信息。"""
        stat = path.stat()
        return {
            "name": path.name,
            "path": str(path),
            "is_dir": path.is_dir(),
            "is_file": path.is_file(),
            "size": stat.st_size,
            "modified": stat.st_mtime,
        }

    def __repr__(self) -> str:
        return f"FileOps(allowed_roots={self.allowed_roots})"


def file_read(path: str) -> str:
    """读取文件的便捷工具函数。"""
    ops = FileOps()
    return ops.read_file(path)


def file_write(path: str, content: str) -> str:
    """写入文件的便捷工具函数。"""
    ops = FileOps()
    return ops.write_file(path, content)


def list_files(path: str) -> list[dict[str, Any]]:
    """列出目录内容的便捷工具函数。"""
    ops = FileOps()
    return ops.list_directory(path)
