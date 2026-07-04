#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""簡単な文字起こしテスト"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# .envファイルを読み込み
load_dotenv()
print(f"OPENAI_API_KEY設定確認: {'設定済み' if os.getenv('OPENAI_API_KEY') else '未設定'}")

# 設定
test_audio = r"X:\audio-transcript\Input\tmp_whisper_20251117_090747\split_APEX Car Redefining Quality Standards with Extended Product _1.mp3"
output_file = r"X:\audio-transcript\test_output.txt"

print(f"テスト対象ファイル: {test_audio}")
print(f"ファイル存在確認: {os.path.exists(test_audio)}")

if os.path.exists(test_audio):
    file_size = os.path.getsize(test_audio)
    print(f"ファイルサイズ: {file_size / 1024 / 1024:.2f} MB")

print("\n文字起こしを開始...")

try:
    # タイムアウトを600秒（10分）に設定
    client = OpenAI(timeout=600.0)

    with open(test_audio, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-1",
            response_format="vtt",
            language="en"  # このファイルは英語
        )

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(response)

        print(f"✓ 成功！出力ファイル: {output_file}")
        print(f"\n最初の500文字:")
        print(response[:500])

except Exception as e:
    print(f"[ERROR] {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()
