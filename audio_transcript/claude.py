"""Claude によるバッチ整形処理。

最適化フロー（japanese_flow）から呼ばれ、重複除去済みの TranscriptItem 群を
動的バッチサイズで整形する。
"""

import time
from typing import List

from audio_transcript.japanese import TranscriptItem
from audio_transcript.runtime import get_settings
from audio_transcript.tokens import estimate_tokens, calculate_optimal_batch_size


def process_with_claude_batch_parallel(client, items: List[TranscriptItem], base_name: str, batch_size: int = None) -> str:
    """並列処理版：動的バッチサイズでClaude APIを使用して最終整形"""
    system_prompt = (
        "あなたはプロの文字起こし編集者です。既に重複除去とマージが完了した文字起こしデータを、"
        "読みやすい形式に整形してください。\n\n"
        "以下のルールに従ってください：\n"
        "1. 内容は一切変更しない（誤字脱字の明らかな修正のみ可）\n"
        "2. 適切な段落分けを行う\n"
        "3. 時刻情報は各段落の冒頭に配置\n"
        "4. 自然な日本語の流れを保つ\n\n"
        "入力されたデータを整形して出力してください。"
    )

    # バッチサイズの自動計算
    if batch_size is None:
        batch_size = calculate_optimal_batch_size(items)
        print(f"  動的バッチサイズ: {batch_size}アイテム/バッチ")

    formatted_parts = []
    total_batches = (len(items) + batch_size - 1) // batch_size

    # バッチサイズごとに処理
    for batch_idx in range(0, len(items), batch_size):
        batch = items[batch_idx:batch_idx + batch_size]
        batch_text = "\n\n".join([f"[{item.time}] {item.text}" for item in batch])
        current_batch_num = (batch_idx // batch_size) + 1

        # トークン数をチェック
        estimated_tokens = estimate_tokens(batch_text) + 200  # システムプロンプト分を追加
        print(f"  バッチ {current_batch_num}/{total_batches}: {len(batch)}アイテム, 推定{estimated_tokens}トークン")

        try:
            response = client.messages.create(
                model=get_settings().config.get("claude_model", "claude-opus-4-20250514"),
                max_tokens=8192,  # 出力トークン数を増加
                temperature=get_settings().config.get("claude_temperature", 0.0),
                system=system_prompt,
                messages=[
                    {"role": "user", "content": batch_text}
                ]
            )

            formatted_text = "".join(block.text for block in response.content)
            formatted_parts.append(formatted_text)

            time.sleep(0.5)  # API制限を考慮

        except Exception as e:
            print(f"    Claude APIエラー: {str(e)}")
            formatted_parts.append(batch_text)  # エラー時は元のテキストを使用

    return "\n\n".join(formatted_parts)
