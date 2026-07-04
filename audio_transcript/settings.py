"""実行時設定（パス・ワーカー数・設定オブジェクト）の集約。

import 時副作用を持たせず、必要になった時点で Settings.load() で構築する。
遅延生成の窓口は runtime.get_settings()。
"""

import multiprocessing as mp
from dataclasses import dataclass
from typing import Any

from audio_transcript import env
from audio_transcript.config import get_config


@dataclass
class Settings:
    input_dir: str
    output_dir: str
    max_workers: int
    transcription_workers: int
    config: Any  # TranscriberConfig

    @classmethod
    def load(cls) -> "Settings":
        """環境を初期化し、パス・APIキー・設定・ワーカー数を確定して Settings を返す。"""
        paths = env.setup_environment()
        env.get_api_keys()
        config = get_config()
        max_workers = min(config.get("max_workers", 8), mp.cpu_count())
        transcription_workers = min(config.get("transcription_workers", 4), mp.cpu_count() // 2)
        return cls(
            input_dir=paths["base_input_dir"],
            output_dir=paths["base_output_dir"],
            max_workers=max_workers,
            transcription_workers=transcription_workers,
            config=config,
        )
