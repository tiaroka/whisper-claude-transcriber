"""日本語特化処理による最適化フローと統合。"""

import os
import re
import concurrent.futures
from datetime import datetime
from typing import Tuple, List

import chardet

from audio_transcript.claude import process_with_claude_batch_parallel
from audio_transcript.clients import create_anthropic_client
from audio_transcript.japanese import JapaneseTextProcessor
from audio_transcript.progress import ProgressManager
from audio_transcript.runtime import get_settings
from audio_transcript.text_utils import natural_sort_key
from audio_transcript.vtt import parse_vtt_to_transcript_items


def process_transcripts_optimized_parallel(input_directory, output_directory, output_prefix="split_"):
    """
    並列処理による最適化版: VTTファイルを読み込み、日本語特化処理で重複除去後、
    Claudeでバッチ処理する
    """
    print("=== 並列処理による最適化フローを開始 ===")
    
    # 日本語テキストプロセッサを初期化
    processor = JapaneseTextProcessor()
    
    # VTT形式のファイルを取得
    vtt_files = []
    
    for filename in os.listdir(input_directory):
        # タイムコード分割で作られる *_part_*.txt は元の split_X_N.txt と重複するため除外
        # （除外しないと optimized_X.txt と optimized_X_N_part.txt が二重生成される）
        if filename.startswith(output_prefix) and filename.endswith(".txt") and "_part_" not in filename:
            file_path = os.path.join(input_directory, filename)
            # VTT形式かチェック
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                    if 'WEBVTT' in content or '-->' in content:
                        vtt_files.append(file_path)
            except:
                pass
    
    if not vtt_files:
        print("文字起こしVTTファイルが見つかりません")
        return
    
    print(f"VTTファイル: {len(vtt_files)}個")
    
    # ファイルをベース名でグループ化
    file_groups = {}
    for file_path in vtt_files:
        filename = os.path.basename(file_path)
        # VTT形式のファイルをグループ化
        match = re.match(rf'{output_prefix}(.+?)_\d+\.txt', filename)
        if match:
            base_name = match.group(1)
            if base_name not in file_groups:
                file_groups[base_name] = []
            file_groups[base_name].append(file_path)
    
    print(f"処理対象グループ数: {len(file_groups)}")
    
    # Claude API設定
    client = create_anthropic_client(required=False)
    if client is None:
        print("警告: ANTHROPIC_API_KEYが設定されていません。Claude処理をスキップします。")
    
    def process_group(args: Tuple[str, List[str], any]) -> Tuple[bool, str, str]:
        """グループ処理のワーカー関数（最適化版）"""
        base_name, files, client = args
        
        try:
            # ファイルを順序でソート
            files.sort(key=lambda x: natural_sort_key(os.path.basename(x)))
            
            # 全VTTファイルからTranscriptItemを作成（タイムスタンプ除去テキストで処理）
            all_items = []
            for file_path in files:
                try:
                    # VTT形式の処理
                    with open(file_path, "rb") as f:
                        raw_data = f.read()
                        result = chardet.detect(raw_data)
                        encoding = result['encoding'] or 'utf-8'
                    
                    with open(file_path, "r", encoding=encoding) as f:
                        content = f.read()
                    
                    if 'WEBVTT' in content or '-->' in content:
                        items = parse_vtt_to_transcript_items(content)
                        if items:
                            all_items.extend(items)
                            print(f"  成功: {file_path} - {len(items)}個のアイテムを読み込み")
                    else:
                        print(f"  警告: {file_path} - VTT形式ではありません")
                        
                except Exception as e:
                    print(f"  ファイル読み込みエラー: {file_path} - {str(e)}")
                    continue
            
            if not all_items:
                return False, f"  {base_name}に有効なアイテムがありません", ""
            
            # 日本語特化処理で重複除去とマージ
            processed_items = processor.process_transcript_items(all_items)
            reduction_rate = (1 - len(processed_items) / len(all_items)) * 100
            
            # Claudeでバッチ処理（設定されている場合）
            if client:
                final_text = process_with_claude_batch_parallel(client, processed_items, base_name)
            else:
                # Claudeが使えない場合は直接保存
                final_text = "\n\n".join([f"[{item.time}] {item.text}" for item in processed_items])
            
            # 結果を保存
            output_filename = f"optimized_{base_name}.txt"
            output_path = os.path.join(output_directory, output_filename)
            
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(f"# 最適化処理による文字起こし結果\n")
                f.write(f"# 処理日時: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# 元ファイル数: {len(files)}\n")
                f.write(f"# 削減率: {reduction_rate:.1f}%\n\n")
                f.write(final_text)
            
            return True, f"✓ {base_name}: {len(all_items)}→{len(processed_items)} ({reduction_rate:.1f}%削減)", output_filename
        
        except Exception as e:
            return False, f"✗ {base_name}: {str(e)}", ""
    
    # 進捗管理を初期化
    progress_manager = ProgressManager(len(file_groups))
    
    # 並列処理でグループを処理
    tasks = [(base_name, files, client) for base_name, files in file_groups.items()]
    processed_count = 0
    error_count = 0
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=get_settings().max_workers) as executor:
        # タスクを投入
        future_to_task = {executor.submit(process_group, task): task for task in tasks}
        
        # 結果を処理
        for future in concurrent.futures.as_completed(future_to_task):
            success, message, output_file = future.result()
            
            if success:
                processed_count += 1
                print(f"  {message}")
            else:
                error_count += 1
                print(f"  {message}")
            
            progress_manager.update_progress(success)
    
    progress_manager.finish()
    print(f"\n並列最適化処理完了: {processed_count}グループ処理, {error_count}エラー")


def create_enhanced_unified_transcript_parallel(input_directory, output_prefix):
    """
    並列処理版: 日本語特化処理を使用して分割されたファイルを統合し、
    高精度な重複除去とテキストマージを行います。
    """
    print("=== 並列処理による日本語特化統合を開始します ===")
    
    # 日本語テキストプロセッサを初期化
    processor = JapaneseTextProcessor()
    
    # corrected_プレフィックスのファイルを取得
    all_files = [f for f in os.listdir(input_directory) if f.startswith(output_prefix)]
    
    if not all_files:
        print(f"統合対象のファイルが見つかりません（プレフィックス: {output_prefix}）")
        return
    
    # ファイルをベース名でグループ化
    file_groups = {}
    for filename in all_files:
        # corrected_audio_1_part_1.txt -> audio_1
        match = re.match(rf'{output_prefix}(.+?)_part_\d+\.txt', filename)
        if match:
            base_name = match.group(1)
            if base_name not in file_groups:
                file_groups[base_name] = []
            file_groups[base_name].append(filename)
    
    print(f"統合対象のグループ数: {len(file_groups)}")
    
    def process_group(args: Tuple[str, List[str]]) -> Tuple[bool, str, str]:
        """グループ処理のワーカー関数"""
        base_name, files = args
        
        try:
            if len(files) <= 1:
                return False, f"スキップ: {base_name} (パートファイルが1つ以下)", ""
            
            # ファイルを順序でソート
            files.sort(key=natural_sort_key)
            
            # 全パートファイルの内容を読み込みTranscriptItemに変換
            all_items = []
            for filename in files:
                file_path = os.path.join(input_directory, filename)
                
                # エンコーディング検出
                with open(file_path, "rb") as f:
                    raw_data = f.read()
                    result = chardet.detect(raw_data)
                    encoding = result['encoding']
                
                try:
                    with open(file_path, "r", encoding=encoding) as f:
                        content = f.read().strip()
                except UnicodeDecodeError:
                    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                        content = f.read().strip()
                
                # VTT形式の場合はパース、それ以外は簡易処理
                if 'WEBVTT' in content or '-->' in content:
                    items = parse_vtt_to_transcript_items(content)
                    all_items.extend(items)
                else:
                    # 単純テキストの場合は1つのアイテムとして処理
                    item = processor.create_transcript_item(content)
                    all_items.append(item)
            
            if not all_items:
                return False, f"警告: {base_name} に有効なアイテムが見つかりません", ""
            
            # 日本語特化処理による統合
            processed_items = processor.process_transcript_items(all_items)
            
            # 統合結果をテキストファイルとして保存
            output_filename = f"enhanced_unified_{base_name}.txt"
            output_path = os.path.join(input_directory, output_filename)
            
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(f"# 並列処理による日本語特化統合結果\n")
                f.write(f"# 元ファイル数: {len(files)}\n")
                f.write(f"# 処理前アイテム数: {len(all_items)}\n")
                f.write(f"# 処理後アイテム数: {len(processed_items)}\n")
                f.write(f"# 重複除去率: {((len(all_items) - len(processed_items)) / len(all_items) * 100):.1f}%\n\n")
                
                for item in processed_items:
                    f.write(f"[{item.time}] {item.text}\n\n")
            
            reduction_rate = ((len(all_items) - len(processed_items)) / len(all_items) * 100)
            return True, f"✓ {base_name}: {len(all_items)}→{len(processed_items)} ({reduction_rate:.1f}%削減)", output_filename
        
        except Exception as e:
            return False, f"✗ {base_name}: {str(e)}", ""
    
    # 進捗管理を初期化
    progress_manager = ProgressManager(len(file_groups))
    
    # 並列処理でグループを統合
    tasks = list(file_groups.items())
    processed_count = 0
    error_count = 0
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=get_settings().max_workers) as executor:
        # タスクを投入
        future_to_task = {executor.submit(process_group, task): task for task in tasks}
        
        # 結果を処理
        for future in concurrent.futures.as_completed(future_to_task):
            success, message, output_file = future.result()
            
            if success:
                processed_count += 1
                print(f"  {message}")
            else:
                error_count += 1
                if "スキップ" not in message:
                    print(f"  {message}")
            
            progress_manager.update_progress(success)
    
    progress_manager.finish()
    print(f"\n並列統合完了: {processed_count}グループ処理, {error_count}エラー")
