#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""音声文字起こしプログラム 起動エントリ（薄いシム）。

実体は audio_transcript パッケージに分割されている。
既存の起動コマンド `python audio_transcriber_202506.py` 互換のために残す。
"""

from audio_transcript.cli import main

if __name__ == "__main__":
    main()
