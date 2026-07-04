#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
音声文字起こしシステム - メインモジュール

このプログラムは、録音ファイルから文字起こしを生成します。
モジュール化された構造により、各処理を担当するモジュールを統合し、
ユーザーインターフェースを提供します。

使用方法:
python audio_transcriber.py
"""

import os
import sys

# 互換性モジュールのインポート
try:
    from compatibility import is_running_in_colab, setup_environment, get_api_keys, install_required_packages
except ImportError:
    print("互換性モジュール (compatibility.py) が見つかりません。")
    print("同じディレクトリに配置してください。")
    sys.exit(1)

# Google Colab環境の場合のみ必要なパッケージをインストール
if is_running_in_colab():
    install_required_packages()

# 環境設定
env_paths = setup_environment()
base_input_dir = env_paths["base_input_dir"]
base_output_dir = env_paths["base_output_dir"]

# APIキーの設定
api_keys = get_api_keys()

# 各モジュールのインポート
from audio_processing import run_audio_conversion
from transcription import run_transcription
from post_processing import run_post_processing

def run_all_processes():
    """
    全ての処理を順番に実行します。
    
    Returns:
        bool: 全ての処理が成功した場合はTrue、失敗した場合はFalse
    """
    print("=== 全ての処理を順番に実行します ===")
    
    # 音声ファイルのエンコードと分割
    input_temp_dir = run_audio_conversion(base_input_dir, base_output_dir)
    if not input_temp_dir:
        print("音声ファイルのエンコードと分割に失敗しました。")
        return False
    
    # 音声からテキストへの変換
    output_temp_dir = run_transcription(base_input_dir, base_output_dir)
    if not output_temp_dir:
        print("音声からテキストへの変換に失敗しました。")
        return False
    
    # Claudeによる文字起こし後処理
    success = run_post_processing(base_output_dir)
    if not success:
        print("Claudeによる文字起こし後処理に失敗しました。")
        return False
    
    print("全ての処理が完了しました。")
    return True

def main():
    """メイン処理を実行します。"""
    print("=== 音声文字起こしプログラム ===")
    print(f"入力ディレクトリ: {base_input_dir}")
    print(f"出力ディレクトリ: {base_output_dir}")
    
    while True:
        print("\n実行する処理を選択してください:")
        print("1. 音声ファイルのエンコードと分割")
        print("2. 音声からテキストへの変換")
        print("3. Claudeによる文字起こし後処理")
        print("4. 全ての処理を順番に実行")
        print("0. 終了")
        
        choice = input("選択 (0-4): ")
        
        if choice == "1":
            run_audio_conversion(base_input_dir, base_output_dir)
        elif choice == "2":
            run_transcription(base_input_dir, base_output_dir)
        elif choice == "3":
            run_post_processing(base_output_dir)
        elif choice == "4":
            run_all_processes()
        elif choice == "0":
            print("プログラムを終了します。")
            break
        else:
            print("無効な選択です。もう一度お試しください。")

if __name__ == "__main__":
    main()
