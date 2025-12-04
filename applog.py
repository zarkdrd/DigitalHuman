# applog.py
"""
按天切换日志并后台清理旧日志
特性：
- 不阻塞主线程：所有文件删除操作都在后台 daemon 线程中执行
- 自动按天 rollover 日志为 app_YYYYMMDD.log
- 同时输出到控制台（如果可用）和当天日志文件
- 提供 isatty/fileno/encoding 接口以兼容某些库
"""

import os
import sys
import time
import threading
from datetime import datetime

def cleanup_logs(log_dir, days=7):
    """删除 log_dir 中 days 天前的 app_*.log 文件，尽量稳健处理权限/被占用情况。"""
    try:
        expire_time = time.time() - days * 86400
        removed_count = 0
        skipped_count = 0
        if not os.path.isdir(log_dir):
            return
        try:
            with os.scandir(log_dir) as it:
                for entry in it:
                    if not entry.is_file():
                        continue
                    name = entry.name
                    if not name.startswith("app_") or not name.endswith(".log"):
                        continue
                    try:
                        st = entry.stat()
                    except Exception:
                        skipped_count += 1
                        continue
                    if st.st_mtime < expire_time:
                        path = entry.path
                        try:
                            os.remove(path)
                            removed_count += 1
                        except PermissionError:
                            skipped_count += 1
                        except FileNotFoundError:
                            pass
                        except Exception:
                            skipped_count += 1
        except Exception:
            # 在某些受限环境 scandir 可能抛异常，降级为 glob
            import glob
            for path in glob.glob(os.path.join(log_dir, "app_*.log")):
                try:
                    if os.path.getmtime(path) < expire_time:
                        try:
                            os.remove(path)
                            removed_count += 1
                        except Exception:
                            skipped_count += 1
                except Exception:
                    skipped_count += 1
        # 仅将简短结果写到原始终端（若可用）
        try:
            out = sys.__stdout__ or sys.stdout
            out.write(f"[Log] cleanup removed={removed_count} skipped={skipped_count} at {datetime.now().isoformat()}\n")
            out.flush()
        except Exception:
            pass
    except Exception:
        # 忽略所有异常，确保不会影响主线程
        try:
            sys.__stdout__.write("[Log] cleanup_logs failed\n")
            sys.__stdout__.flush()
        except Exception:
            pass

class DailyLogger:
    """Logger：把输出写到原始终端（若可用）和按天的日志文件。"""

    def __init__(self, log_dir, days_to_keep=7):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        # 使用 sys.__stdout__ 作为优先控制台输出，如果不可用回退到 sys.stdout
        self.terminal = sys.__stdout__ if getattr(sys, "__stdout__", None) else sys.stdout
        self.lock = threading.Lock()
        self.current_date = datetime.now().strftime("%Y%m%d")
        self.days_to_keep = days_to_keep
        self._open_logfile()

    def _open_logfile(self):
        path = os.path.join(self.log_dir, f"app_{self.current_date}.log")
        # 使用 append 模式，encoding utf-8
        try:
            self.log = open(path, "a", encoding="utf-8")
        except Exception:
            # 若打开失败，fallback 到一个内存 dummy file-like object
            self.log = None

    def _rollover_if_needed(self):
        today = datetime.now().strftime("%Y%m%d")
        if today != self.current_date:
            with self.lock:
                if today != self.current_date:
                    try:
                        if self.log:
                            self.log.close()
                    except Exception:
                        pass
                    self.current_date = today
                    self._open_logfile()
                    # 切换日志时启动一次后台清理（daemon，非阻塞）
                    try:
                        t = threading.Thread(target=cleanup_logs, args=(self.log_dir, self.days_to_keep), daemon=True)
                        t.start()
                    except Exception:
                        pass

    def write(self, message):
        # 某些库会以空字符串或单个换行调用 write
        try:
            self._rollover_if_needed()
            with self.lock:
                # 写终端
                try:
                    if self.terminal:
                        self.terminal.write(message)
                except Exception:
                    pass
                # 写日志文件
                try:
                    if self.log:
                        self.log.write(message)
                except Exception:
                    pass
                # flush both
                try:
                    if self.terminal:
                        self.terminal.flush()
                except Exception:
                    pass
                try:
                    if self.log:
                        self.log.flush()
                except Exception:
                    pass
        except Exception:
            # 保证不会因为日志导致主流程异常
            pass

    def flush(self):
        with self.lock:
            try:
                if self.terminal:
                    self.terminal.flush()
            except Exception:
                pass
            try:
                if self.log:
                    self.log.flush()
            except Exception:
                pass

    # 兼容部分库：提供 isatty/fileno/encoding 等属性
    def isatty(self):
        try:
            return self.terminal.isatty()
        except Exception:
            return False

    def fileno(self):
        try:
            return getattr(self.terminal, "fileno", lambda: 1)()
        except Exception:
            return 1

    @property
    def encoding(self):
        try:
            return getattr(self.terminal, "encoding", "utf-8")
        except Exception:
            return "utf-8"

    def close(self):
        try:
            if self.log:
                self.log.close()
        except Exception:
            pass

_global_logger = None

def _start_periodic_cleanup(log_dir, days=7, interval_seconds=3600):
    def _worker():
        while True:
            try:
                cleanup_logs(log_dir, days)
            except Exception:
                pass
            time.sleep(interval_seconds)
    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return t

def setup_logging(log_dir="./logs", cleanup_days=7, cleanup_interval_seconds=3600):
    """安装 DailyLogger（替换 sys.stdout/sys.stderr）并启动后台清理线程（非阻塞）。"""
    global _global_logger
    if _global_logger is not None:
        return _global_logger

    if not os.path.exists(log_dir):
        try:
            os.makedirs(log_dir, exist_ok=True)
        except Exception:
            # 若目录创建失败，仍然继续（写入当前目录）
            log_dir = "."

    _global_logger = DailyLogger(log_dir, days_to_keep=cleanup_days)
    # 替换 stdout/stderr
    sys.stdout = _global_logger
    sys.stderr = _global_logger

    # 启动一次后台即时清理和周期清理（均为 daemon，不阻塞）
    try:
        threading.Thread(target=cleanup_logs, args=(log_dir, cleanup_days), daemon=True).start()
    except Exception:
        pass
    _start_periodic_cleanup(log_dir, days=cleanup_days, interval_seconds=cleanup_interval_seconds)

    return _global_logger

def get_current_logfile():
    global _global_logger
    if _global_logger is None:
        return None
    return os.path.join(_global_logger.log_dir, f"app_{_global_logger.current_date}.log")
