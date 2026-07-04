"""Claude処理向けのトークン数推定とバッチサイズ計算。"""

from typing import List

from .japanese import TranscriptItem


def estimate_tokens(text: str) -> int:
    """テキストのトークン数を推定（日本語：約0.5文字/トークン、英語：約0.25単語/トークン）"""
    # 日本語文字（ひらがな、カタカナ、漢字）とその他を分けて計算
    japanese_chars = sum(1 for c in text if '぀' <= c <= 'ゟ' or '゠' <= c <= 'ヿ' or '一' <= c <= '龯')
    other_chars = len(text) - japanese_chars

    # 日本語：2文字≈1トークン、英語：4文字≈1トークン
    estimated_tokens = (japanese_chars / 2) + (other_chars / 4)
    return int(estimated_tokens * 1.2)  # 安全マージンとして20%追加


def calculate_optimal_batch_size(items: List[TranscriptItem], max_context_tokens: int = 150000) -> int:
    """アイテムリストから最適なバッチサイズを計算"""
    if not items:
        return 10

    # システムプロンプトのトークン数を推定
    system_prompt_tokens = 200  # 固定値として推定

    # 平均アイテム長を計算
    avg_item_length = sum(len(f"[{item.time}] {item.text}") for item in items[:min(10, len(items))]) / min(10, len(items))
    avg_tokens_per_item = estimate_tokens(f"sample text of length {avg_item_length}" * int(avg_item_length / 30))

    # 安全なバッチサイズを計算
    safe_tokens_for_content = max_context_tokens - system_prompt_tokens - 1000  # 1000トークンをレスポンス用に確保
    optimal_batch_size = max(1, min(50, int(safe_tokens_for_content / max(avg_tokens_per_item, 100))))

    return optimal_batch_size
