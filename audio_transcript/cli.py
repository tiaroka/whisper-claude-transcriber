"""対話メニュー（CLIエントリポイント）。"""

import multiprocessing as mp
import time

from audio_transcript.flows import run_audio_conversion_parallel, run_transcription_parallel
from audio_transcript.japanese_flow import (
    process_transcripts_optimized_parallel, create_enhanced_unified_transcript_parallel,
)
from audio_transcript.runtime import get_settings
from audio_transcript.tempdir import TempDirectoryManager


def main():
    """メイン処理を実行します。"""
    print("=== 音声文字起こしプログラム（改良版） ===")
    print(f"入力ディレクトリ: {get_settings().input_dir}")
    print(f"出力ディレクトリ: {get_settings().output_dir}")
    print(f"並列処理設定: 音声変換{get_settings().max_workers}ワーカー, 文字起こし{get_settings().transcription_workers}ワーカー")
    
    while True:
        print("\n実行する処理を選択してください:")
        print("1. 音声ファイルのエンコードと分割")
        print("2. 音声からテキストへの変換")
        print("3. 最適化フロー: Whisper → 日本語処理 → Claude（推奨）")
        print("4. 日本語特化処理による高精度統合")
        print("5. 全ての処理を順番に実行（推奨）")
        print("6. 並列処理設定の確認・変更")
        print("7. 全般設定変更")
        print("0. 終了")
        
        choice = input("選択 (0-7): ")
        
        if choice == "1":
            run_audio_conversion_parallel()
        elif choice == "2":
            run_transcription_parallel()
        elif choice == "3":
            print("=== 最適化フロー: Whisper → 日本語処理 → Claude（並列処理版） ===")
            print("VTTファイルを読み込み、重複除去後にClaude処理を行います。")
            # 最新の一時ディレクトリを取得
            temp_manager = TempDirectoryManager(get_settings().output_dir)
            latest_temp_dir = temp_manager.find_latest_temp_directory()
            if latest_temp_dir:
                process_transcripts_optimized_parallel(latest_temp_dir, get_settings().output_dir)
            else:
                print("一時ディレクトリが見つかりません。先に音声変換と文字起こしを実行してください。")
        elif choice == "4":
            print("=== 並列処理による日本語特化処理による高精度統合を開始します ===")
            create_enhanced_unified_transcript_parallel(get_settings().output_dir, "corrected_")
        elif choice == "5":
            total_start_time = time.time()
            print("=== 最適化フローで全処理を並列実行（推奨） ===")
            
            run_audio_conversion_parallel()
            run_transcription_parallel()
            print("=== 最適化フロー: Whisper → 日本語処理 → Claude（並列処理版） ===")
            temp_manager = TempDirectoryManager(get_settings().output_dir)
            latest_temp_dir = temp_manager.find_latest_temp_directory()
            if latest_temp_dir:
                process_transcripts_optimized_parallel(latest_temp_dir, get_settings().output_dir)
            
            total_time = time.time() - total_start_time
            print(f"\n🎉 全ての処理が完了しました！")
            print(f"総処理時間: {total_time:.1f}秒 ({total_time/60:.1f}分)")
        elif choice == "6":
            print(f"\n現在の並列処理設定:")
            print(f"  音声変換最大ワーカー数: {get_settings().max_workers}")
            print(f"  文字起こし最大ワーカー数: {get_settings().transcription_workers}")
            print(f"  CPU数: {mp.cpu_count()}")
            print(f"\n注意: 設定変更にはプログラム再起動が必要です")
        elif choice == "7":
            get_settings().config.interactive_config()
            # 設定変更後は再起動を推奨
            print("\n注意: 設定変更を反映するにはプログラムを再起動してください。")
        elif choice == "0":
            print("プログラムを終了します。")
            break
        else:
            print("無効な選択です。もう一度お試しください。")
