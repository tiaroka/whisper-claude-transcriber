#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""簡単なWhisper APIテスト"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

print("=== Whisper API接続テスト ===")
print(f"OpenAI API Key: {'設定済み' if os.getenv('OPENAI_API_KEY') else '未設定'}")

try:
    # タイムアウトを長めに設定
    client = OpenAI(timeout=600.0)

    # APIバージョン確認
    print(f"OpenAIライブラリバージョン: {client._version}")

    # 簡単な接続テスト（modelsリスト取得）
    print("\nAPI接続テスト中...")
    models = client.models.list()
    print("✓ API接続成功！")

    # Whisperモデルの確認
    whisper_models = [m for m in models.data if 'whisper' in m.id.lower()]
    if whisper_models:
        print(f"\nWhisperモデル: {[m.id for m in whisper_models]}")
    else:
        print("\nWhisperモデルが見つかりません")

except Exception as e:
    print(f"[ERROR] {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()
