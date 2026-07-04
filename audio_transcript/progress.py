"""並列処理の進捗管理。"""

import threading
import time


class ProgressManager:
    """並列処理の進捗管理クラス"""

    def __init__(self, total_tasks: int):
        self.total_tasks = total_tasks
        self.completed_tasks = 0
        self.failed_tasks = 0
        self.lock = threading.Lock()
        self.start_time = time.time()

    def update_progress(self, success: bool = True):
        """進捗を更新"""
        with self.lock:
            if success:
                self.completed_tasks += 1
            else:
                self.failed_tasks += 1

            total_processed = self.completed_tasks + self.failed_tasks
            elapsed_time = time.time() - self.start_time

            if total_processed > 0:
                avg_time = elapsed_time / total_processed
                remaining_tasks = self.total_tasks - total_processed
                estimated_remaining = avg_time * remaining_tasks

                print(f"\r進捗: {total_processed}/{self.total_tasks} "
                      f"(成功: {self.completed_tasks}, 失敗: {self.failed_tasks}) "
                      f"経過時間: {elapsed_time:.1f}s "
                      f"残り予想: {estimated_remaining:.1f}s", end="", flush=True)

    def finish(self):
        """進捗管理を終了"""
        elapsed_time = time.time() - self.start_time
        print(f"\n完了: 総処理時間 {elapsed_time:.1f}s")
        print(f"成功: {self.completed_tasks}, 失敗: {self.failed_tasks}")
