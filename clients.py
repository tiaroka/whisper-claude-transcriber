"""OpenAI / Anthropic クライアント生成と APIキー検証の一元化。

キー取得・検証・クライアント生成を単一の窓口に集約する。厳格（未設定なら例外）と
寛容（未設定なら None）の振る舞いは引数で選べるようにし、呼び出し側の既存挙動を維持する。
"""

import os
from openai import OpenAI
import anthropic


def get_openai_api_key(required: bool = True):
    """環境変数 OPENAI_API_KEY を取得する。required=True で未設定なら ValueError。"""
    key = os.getenv("OPENAI_API_KEY")
    if required and not key:
        raise ValueError("OPENAI_API_KEY環境変数が設定されていません")
    return key


def get_anthropic_api_key(required: bool = True):
    """環境変数 ANTHROPIC_API_KEY を取得する。required=True で未設定なら ValueError。"""
    key = os.getenv("ANTHROPIC_API_KEY")
    if required and not key:
        raise ValueError("ANTHROPIC_API_KEY環境変数が設定されていません")
    return key


def create_openai_client(timeout: float = 600.0):
    """OpenAIクライアントを生成する。キー未設定なら ValueError。"""
    return OpenAI(api_key=get_openai_api_key(), timeout=timeout)


def create_anthropic_client(api_key: str = None, required: bool = True):
    """Anthropicクライアントを生成する。

    api_key を渡せばそれを使用（ワーカーへ引数伝搬済みのケース）。
    required=False かつキー未設定なら None を返す（Claude処理スキップ用）。
    """
    key = api_key or get_anthropic_api_key(required=required)
    if not key:
        return None
    return anthropic.Anthropic(api_key=key)
