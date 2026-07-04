"""Claude による文字起こし後処理（整形・バッチ・リトライ）。"""

import os
import re
import time
import concurrent.futures
from pathlib import Path
from typing import List, Tuple

import chardet
import anthropic

from audio_transcript.clients import create_anthropic_client, get_anthropic_api_key
from audio_transcript.japanese import TranscriptItem
from audio_transcript.progress import ProgressManager
from audio_transcript.runtime import get_settings
from audio_transcript.tokens import estimate_tokens, calculate_optimal_batch_size


def claude_processing_worker(args: Tuple[str, str, str, str]) -> Tuple[bool, str, str]:
    """Claudeによる後処理のワーカー関数"""
    input_path, output_path, system_prompt, anthropic_api_key = args
    
    try:
        client = create_anthropic_client(api_key=anthropic_api_key)

        # エンコーディングを検出
        with open(input_path, "rb") as f:
            raw_data = f.read()
            result = chardet.detect(raw_data)
            encoding = result['encoding']
        
        try:
            with open(input_path, "r", encoding=encoding) as file:
                text_content = file.read()
        except UnicodeDecodeError:
            with open(input_path, "r", encoding="utf-8", errors="replace") as file:
                text_content = file.read()

        response = client.messages.create(
            model=get_settings().config.get("claude_model", "claude-opus-4-20250514"),
            max_tokens=4096,
            temperature=get_settings().config.get("claude_temperature", 0.0),
            system=system_prompt,
            messages=[
                {"role": "user", "content": text_content}
            ]
        )

        corrected_text = "".join(block.text for block in response.content)

        with open(output_path, "w", encoding="utf-8") as file:
            file.write(corrected_text)

        return True, f"✓ {Path(output_path).name}", output_path

    except anthropic.APIError as e:
        if e.status_code == 529:
            return False, f"⏳ {Path(input_path).name}: 過負荷エラー", input_path
        else:
            return False, f"✗ {Path(input_path).name}: {str(e)}", input_path
    except Exception as e:
        return False, f"✗ {Path(input_path).name}: {str(e)}", input_path


def process_files_with_claude_parallel(input_directory, output_directory, output_prefix):
    """並列処理によるClaude後処理"""
    anthropic_api_key = get_anthropic_api_key()

    files_in_directory = os.listdir(input_directory)
    file_pattern = re.compile(r'^split_(.+?)_\d+_part_\d+\.txt$')

    # 特記事項の処理
    SPECIAL_NOTES = """
    - 特にありません。
    - 数値やデータは正確に転記
    """
    special_notes = SPECIAL_NOTES.strip() if SPECIAL_NOTES.strip() else "特にありません"

    system_prompt = (
        "あなたはプロの文字起こし者です。WEBVTT形式の字幕ファイルを、以下のルールに従って厳密に文字起こしを行ってください：\n\n"
        "1. 絶対に守るべき規則:\n"
        "- 各発言は独立した段落として扱い、複数の発言を結合しない\n"
        "- 発言者の言葉を一字一句そのまま書き起こす\n"
        "- 文脈による補足や説明は一切加えない\n"
        "- 話者の言葉遣いや口調をそのまま維持する\n"
        "2. 書き起こし形式:\n"
        "- 各発言の最後に時刻情報を (開始時刻 - 終了時刻) の形式で付ける\n"
        "- 誤字脱字の修正のみ可能\n"
        "- 複数の発言をまとめたり要約したりしない\n\n"
        f"3. 特記事項:\n{special_notes}\n\n"
        "入力されたWEBVTT形式の字幕ファイルを、上記ルールに従って1発言ずつ忠実に書き起こしてください。"
    )

    # 処理対象ファイルを準備
    tasks = []
    for filename in files_in_directory:
        if file_pattern.match(filename):
            input_path = os.path.join(input_directory, filename)
            output_path = os.path.join(output_directory, output_prefix + filename[len("split_"):])

            if not os.path.exists(output_path):
                tasks.append((input_path, output_path, system_prompt, anthropic_api_key))

    if not tasks:
        print("処理対象のファイルが見つかりません。")
        return []

    print(f"並列Claude処理開始: {len(tasks)}ファイル, {get_settings().transcription_workers}ワーカー")
    
    # 進捗管理を初期化
    progress_manager = ProgressManager(len(tasks))
    
    processed_count = 0
    error_count = 0
    failed_files = []
    
    # ThreadPoolExecutorを使用して並列処理（API制限を考慮）
    with concurrent.futures.ThreadPoolExecutor(max_workers=get_settings().transcription_workers) as executor:
        # タスクを投入
        future_to_task = {executor.submit(claude_processing_worker, task): task for task in tasks}
        
        # 結果を処理
        for future in concurrent.futures.as_completed(future_to_task):
            success, message, file_path = future.result()
            
            if success:
                processed_count += 1
            else:
                error_count += 1
                if "過負荷エラー" in message:
                    failed_files.append(file_path)
            
            progress_manager.update_progress(success)
            
            # API制限を考慮して少し待機
            time.sleep(0.5)
    
    progress_manager.finish()
    
    return failed_files


def retry_failed_files_parallel(failed_files, output_directory, output_prefix):
    """並列処理による失敗ファイルのリトライ"""
    if not failed_files:
        return []
    
    print(f"失敗したファイルを並列リトライしています... ({len(failed_files)}ファイル)")
    
    # Claude処理を再実行
    still_failed = process_files_with_claude_parallel(
        os.path.dirname(failed_files[0]), 
        output_directory, 
        output_prefix
    )
    
    return still_failed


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
