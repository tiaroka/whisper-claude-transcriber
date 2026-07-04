"""音声変換・文字起こし・後処理の実行フロー。"""

import time

from audio_transcript.audio import process_files_parallel, process_audio_files_parallel
from audio_transcript.claude import process_files_with_claude_parallel, retry_failed_files_parallel
from audio_transcript.runtime import get_settings
from audio_transcript.tempdir import TempDirectoryManager
from audio_transcript.text_utils import (
    concatenate_transcripts, split_text_files_by_timecode, concatenate_split_files,
)
from audio_transcript.whisper import ParallelAudioTranscriber


def run_audio_conversion_parallel():
    """並列処理による音声ファイルをエンコードして分割する処理を実行します。"""
    print("=== 並列処理による音声ファイルのエンコードと分割を開始します ===")
    print(f"並列処理設定: 最大{get_settings().max_workers}ワーカー")
    
    # 一時ディレクトリのクリーンアップ
    manager = TempDirectoryManager(get_settings().input_dir)
    manager.clear_all_temp_directories()
    
    manager = TempDirectoryManager(get_settings().output_dir)
    manager.clear_all_temp_directories()
    
    # TempDirectoryManagerのインスタンスを作成
    temp_manager = TempDirectoryManager(get_settings().input_dir)
    
    try:
        # 一時ディレクトリを取得または作成
        temp_directory = temp_manager.get_or_create_temp_directory()
        print(f"使用する一時ディレクトリ: {temp_directory}")
        
        # 並列処理によるファイル処理
        start_time = time.time()
        results = process_files_parallel(get_settings().input_dir, temp_directory)
        conversion_time = time.time() - start_time
        
        print(f"\n音声変換完了: {conversion_time:.1f}秒")
        print(f"エンコードされたファイルは {temp_directory} に保存されています。")
        
        # 並列処理による音声ファイルの分割（設定から読み込み）
        segment_length_ms = get_settings().config.get("segment_length_minutes", 20) * 60 * 1000
        overlap_ms = get_settings().config.get("overlap_seconds", 5) * 1000
        
        start_time = time.time()
        process_audio_files_parallel(temp_directory, segment_length_ms, overlap_ms)
        split_time = time.time() - start_time
        
        print(f"\n音声分割完了: {split_time:.1f}秒")
        print(f"総処理時間: {conversion_time + split_time:.1f}秒")
        
    except Exception as e:
        print(f"処理中にエラーが発生しました: {str(e)}")


def run_transcription_parallel():
    """並列処理による音声からテキストへの変換処理を実行します。"""
    print("=== 並列処理による音声からテキストへの変換を開始します ===")
    print(f"並列処理設定: 最大{get_settings().transcription_workers}ワーカー（API制限考慮）")
    
    output_prefix = "split_"
    
    # Input用の一時ディレクトリを取得（既に作成されていると仮定）
    input_temp_manager = TempDirectoryManager(get_settings().input_dir)
    input_temp_directory = input_temp_manager.get_or_create_temp_directory()
    
    # Output用の新しい一時ディレクトリを作成
    output_temp_manager = TempDirectoryManager(get_settings().output_dir)
    output_temp_directory = output_temp_manager.create_temp_directory()
    
    try:
        start_time = time.time()
        
        transcriber = ParallelAudioTranscriber(
            get_settings().input_dir, get_settings().output_dir, 
            input_temp_directory, output_temp_directory, output_prefix
        )
        transcriber.process_files_parallel()
        
        transcription_time = time.time() - start_time
        
        print(f"\n文字起こし完了: {transcription_time:.1f}秒")
        print(f"文字起こし結果は {output_temp_directory} に保存されています。")
        
        # 文字起こし結果の結合
        concatenate_transcripts(get_settings().output_dir, output_prefix)
        
        # 文字起こし結果の分割
        temp_dir = output_temp_manager.get_or_create_temp_directory()
        split_text_files_by_timecode(temp_dir)
        
    except Exception as e:
        print(f"処理中にエラーが発生しました: {str(e)}")


def run_post_processing_parallel():
    """並列処理によるClaude文字起こし後処理を実行します。"""
    print("=== 並列処理によるClaude文字起こし後処理を開始します ===")
    print(f"並列処理設定: 最大{get_settings().transcription_workers}ワーカー（API制限考慮）")
    
    output_prefix = "corrected_"
    
    # TempDirectoryManagerのインスタンスを作成
    temp_manager = TempDirectoryManager(get_settings().output_dir)
    
    try:
        # 最新の一時ディレクトリを取得
        latest_temp_dir = temp_manager.find_latest_temp_directory()
        
        if not latest_temp_dir:
            print("出力ディレクトリに一時ディレクトリが見つかりません。")
            return
        
        print(f"最新の一時ディレクトリ内のファイルを処理しています: {latest_temp_dir}")
        
        # 並列処理によるClaude後処理
        start_time = time.time()
        failed_files = process_files_with_claude_parallel(latest_temp_dir, get_settings().output_dir, output_prefix)
        processing_time = time.time() - start_time
        
        print(f"\nClaude処理完了: {processing_time:.1f}秒")
        
        if failed_files:
            print(f"初回の処理が完了しました。{len(failed_files)}個のファイルが過負荷エラーで失敗しました。")
            
            start_time = time.time()
            still_failed = retry_failed_files_parallel(failed_files, get_settings().output_dir, output_prefix)
            retry_time = time.time() - start_time
            
            print(f"リトライ処理完了: {retry_time:.1f}秒")
            
            if still_failed:
                print(f"リトライ後も、{len(still_failed)}個のファイルが失敗しました:")
                for file in still_failed:
                    print(f"  - {file}")
            else:
                print("リトライ後、すべてのファイルの処理に成功しました。")
        else:
            print("初回の試行ですべてのファイルの処理に成功しました。")
        
        # 結合処理
        concatenate_split_files(get_settings().output_dir, "merged_", output_prefix)
        
        print(f"総Claude処理時間: {processing_time + (retry_time if 'retry_time' in locals() else 0):.1f}秒")
        
    except Exception as e:
        print(f"処理中にエラーが発生しました: {str(e)}")
