#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
後処理モジュール

このモジュールはClaudeを使用して文字起こし結果の後処理を行う機能を提供します。
タイムスタンプの処理、ファイルの結合・分割、文字起こし結果の整形などを行います。
"""

import os
import re
import time
import anthropic

from config import (
    CLAUDE_MODEL,
    CLAUDE_MAX_TOKENS,
    CLAUDE_TEMPERATURE,
    SPLIT_PREFIX,
    CORRECTED_PREFIX,
    MERGED_PREFIX,
    get_claude_system_prompt
)
from utils import natural_sort_key, read_file_with_auto_encoding, read_lines_with_auto_encoding
from audio_processing import TempDirectoryManager

def process_files_with_claude(input_directory, output_directory, output_prefix=CORRECTED_PREFIX):
    """
    指定されたディレクトリ内のファイルをClaudeで処理します。
    
    Args:
        input_directory (str): 入力ディレクトリのパス
        output_directory (str): 出力ディレクトリのパス
        output_prefix (str, optional): 出力ファイルの接頭辞
        
    Returns:
        list: 処理に失敗したファイルのリスト
    """
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
    if not anthropic_api_key:
        raise ValueError("ANTHROPIC_API_KEY環境変数が設定されていません")

    client = anthropic.Anthropic(api_key=anthropic_api_key)

    files_in_directory = os.listdir(input_directory)
    print(f"ディレクトリ内のファイル: {files_in_directory}")

    file_pattern = re.compile(r'^split_(.+?)_\d+_part_\d+\.txt$')

    failed_files = []

    # システムプロンプトの取得
    system_prompt = get_claude_system_prompt()

    for filename in files_in_directory:
        if file_pattern.match(filename):
            input_path = os.path.join(input_directory, filename)
            output_path = os.path.join(output_directory, output_prefix + filename[len(SPLIT_PREFIX):])

            if os.path.exists(output_path):
                print(f"既に処理済みのファイルをスキップします: {output_path}")
                continue

            print(f"ファイルを処理中: {input_path}")

            try:
                # ファイルの内容を読み込み
                text_content = read_file_with_auto_encoding(input_path)

                # Claudeによる処理
                response = client.messages.create(
                    model=CLAUDE_MODEL,
                    max_tokens=CLAUDE_MAX_TOKENS,
                    temperature=CLAUDE_TEMPERATURE,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": text_content}
                    ]
                )

                # レスポンスからテキストを抽出
                corrected_text = "".join(block.text for block in response.content)

                # 結果を保存
                with open(output_path, "w", encoding="utf-8") as file:
                    file.write(corrected_text)

                print(f"処理完了し保存しました: {output_path}")

            except anthropic.APIError as e:
                if e.status_code == 529:
                    print(f"エラー529（過負荷）がファイル {input_path} の処理中に発生しました。後でリトライします。")
                    failed_files.append(input_path)
                else:
                    print(f"ファイル {input_path} の処理中にエラーが発生しました: {str(e)}")
            except Exception as e:
                print(f"ファイル {input_path} の処理中にエラーが発生しました: {str(e)}")
        else:
            print(f"パターンに一致しないファイルをスキップします: {filename}")

    return failed_files

def retry_failed_files(failed_files, output_directory, output_prefix=CORRECTED_PREFIX):
    """
    処理に失敗したファイルをリトライします。
    
    Args:
        failed_files (list): 失敗したファイルのパスのリスト
        output_directory (str): 出力ディレクトリのパス
        output_prefix (str, optional): 出力ファイルの接頭辞
        
    Returns:
        list: リトライ後も失敗したファイルのリスト
    """
    print("失敗したファイルをリトライしています...")
    still_failed = []
    for file_path in failed_files:
        print(f"ファイルをリトライ中: {file_path}")
        retry_failed = process_files_with_claude(os.path.dirname(file_path), output_directory, output_prefix)
        if retry_failed:
            still_failed.extend(retry_failed)
        time.sleep(5)  # 過負荷を避けるために、リトライの間に小さな遅延を追加
    return still_failed

def aggregate_timestamps(text, segment_size=3):
    """
    複数の発言をセグメント化し、各セグメントの開始時にのみタイムスタンプを表示します。
    
    Args:
        text (str): 処理するテキスト
        segment_size (int, optional): セグメントサイズ
        
    Returns:
        str: 処理後のテキスト
    """
    # VTT形式のタイムスタンプと発言テキストのペアを抽出
    pattern = r'(\d{2}:\d{2}:\d{2}\.\d{3} --> \d{2}:\d{2}:\d{2}\.\d{3})\n(.*?)(?=\n\d{2}:\d{2}:\d{2}\.\d{3}|\Z)'
    pairs = re.findall(pattern, text, re.DOTALL)
    
    result = []
    for i, (timestamp, content) in enumerate(pairs):
        if i % segment_size == 0:
            # セグメントの先頭にタイムスタンプを追加
            start_time = re.match(r'(\d{2}:\d{2}:\d{2})\.\d{3}', timestamp).group(1)
            result.append(f"[{start_time}]")
        
        # コンテンツを追加（整形して）
        cleaned_content = content.strip()
        if cleaned_content:
            result.append(cleaned_content)
    
    return '\n'.join(result)

def concatenate_split_files(input_directory, new_prefix=MERGED_PREFIX, prefix=CORRECTED_PREFIX):
    """
    指定したディレクトリ内で、同じベース名を持ち、パート番号で分割されたファイルを探し、
    それらの内容を一つのファイルに結合します。
    
    Args:
        input_directory (str): 入力ディレクトリのパス
        new_prefix (str, optional): 新しいファイルの接頭辞
        prefix (str, optional): 処理対象ファイルの接頭辞
    """
    try:
        # ファイル名リストの取得
        all_files = [f for f in os.listdir(input_directory) if f.startswith(prefix) and not f.startswith(new_prefix)]

        # ファイルをグループ化
        file_groups = {}
        for filename in all_files:
            match = re.match(r'(.+)_part(\d+)\.txt', filename)
            if match:
                base_name, part_num = match.groups()
                if base_name not in file_groups:
                    file_groups[base_name] = []
                file_groups[base_name].append((int(part_num), filename))

        # 各グループを処理
        for base_name, files in file_groups.items():
            if len(files) > 1:  # 複数のパートがある場合のみ処理
                output_file_name = f"{new_prefix}{base_name}.txt"
                output_file_path = os.path.join(input_directory, output_file_name)

                with open(output_file_path, 'w', encoding='utf-8') as output_file:
                    for _, filename in sorted(files):
                        file_path = os.path.join(input_directory, filename)
                        
                        # ファイルの内容を読み込み
                        content = read_file_with_auto_encoding(file_path)
                        
                        # ファイル名をヘッダーとして追加
                        output_file.write(f"### {filename}\n\n")
                        
                        # タイムスタンプを集約
                        aggregated_content = aggregate_timestamps(content)
                        output_file.write(aggregated_content + "\n\n")

                print(f"Files for {base_name} have been concatenated into: {output_file_path}")
            else:
                print(f"Skipping {base_name} as it doesn't have multiple parts.")

    except Exception as e:
        print(f"An error occurred: {e}")

def run_post_processing(base_output_dir):
    """
    Claudeによる文字起こし後処理を実行します。
    
    Args:
        base_output_dir (str): 出力ディレクトリのパス
        
    Returns:
        bool: 処理が成功した場合はTrue、失敗した場合はFalse
    """
    print("=== Claudeによる文字起こし後処理を開始します ===")
    
    output_prefix = CORRECTED_PREFIX
    
    # TempDirectoryManagerのインスタンスを作成
    temp_manager = TempDirectoryManager(base_output_dir)
    
    try:
        # 最新の一時ディレクトリを取得
        latest_temp_dir = temp_manager.find_latest_temp_directory()
        
        if not latest_temp_dir:
            print("出力ディレクトリに一時ディレクトリが見つかりません。")
            return False
        
        print(f"最新の一時ディレクトリ内のファイルを処理しています: {latest_temp_dir}")
        
        # Claudeによる文字起こし後処理
        failed_files = process_files_with_claude(latest_temp_dir, base_output_dir, output_prefix)
        
        if failed_files:
            print(f"初回の処理が完了しました。{len(failed_files)}個のファイルが過負荷エラーで失敗しました。")
            still_failed = retry_failed_files(failed_files, base_output_dir, output_prefix)
            
            if still_failed:
                print(f"リトライ後も、{len(still_failed)}個のファイルが失敗しました:")
                for file in still_failed:
                    print(f"  - {file}")
                return False
            else:
                print("リトライ後、すべてのファイルの処理に成功しました。")
        else:
            print("初回の試行ですべてのファイルの処理に成功しました。")
        
        # 結合処理
        concatenate_split_files(base_output_dir, MERGED_PREFIX, output_prefix)
        
        return True
        
    except Exception as e:
        print(f"処理中にエラーが発生しました: {str(e)}")
        return False
