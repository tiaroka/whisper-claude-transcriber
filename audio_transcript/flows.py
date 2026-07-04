"""音声変換・文字起こし・後処理の実行フロー。"""

import time

from audio_transcript.audio import process_files_parallel, process_audio_files_parallel
from audio_transcript.runtime import get_settings
from audio_transcript.tempdir import TempDirectoryManager
from audio_transcript.text_utils import concatenate_transcripts, split_text_files_by_timecode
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
