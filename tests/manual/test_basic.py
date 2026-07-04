#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
音声文字起こしプログラムの基本的な環境チェックスクリプト
"""

import os
import sys
from pathlib import Path

print("=== 音声文字起こしプログラム 環境チェック ===\n")

# APIキーの確認
print("1. 環境変数チェック:")
openai_key = os.getenv('OPENAI_API_KEY')
anthropic_key = os.getenv('ANTHROPIC_API_KEY')

print(f"   OPENAI_API_KEY: {'✓ 設定済み' if openai_key else '✗ 未設定'}")
print(f"   ANTHROPIC_API_KEY: {'✓ 設定済み' if anthropic_key else '✗ 未設定'}")

if not openai_key or not anthropic_key:
    print("\n   ⚠️  APIキーが設定されていません。")
    print("   環境変数を設定するか、.envファイルを作成してください。")

# ディレクトリの確認
print("\n2. ディレクトリチェック:")
input_exists = Path('Input').exists()
output_exists = Path('Output').exists()

print(f"   Input: {'✓ 存在' if input_exists else '✗ 存在しない'}")
print(f"   Output: {'✓ 存在' if output_exists else '✗ 存在しない'}")

# テストファイルの確認
print("\n3. Inputフォルダ内のファイル:")
if input_exists:
    files = list(Path('Input').iterdir())
    if files:
        print(f"   {len(files)}個のファイルが見つかりました:")
        for f in files[:5]:  # 最初の5ファイルのみ表示
            # サポートされるファイル形式をチェック
            supported_audio = ['.m4a', '.aac', '.mp3', '.wav']
            supported_video = ['.mp4', '.avi', '.mov']
            
            if any(f.suffix.lower() == ext for ext in supported_audio):
                file_type = "音声"
            elif any(f.suffix.lower() == ext for ext in supported_video):
                file_type = "動画"
            else:
                file_type = "その他"
            
            print(f"   - {f.name} ({file_type})")
        
        if len(files) > 5:
            print(f"   ... 他 {len(files) - 5} ファイル")
    else:
        print("   ⚠️  ファイルが見つかりません。")
        print("   テスト用の音声/動画ファイルをInputフォルダに配置してください。")
else:
    print("   ⚠️  Inputフォルダが存在しません。")

# 依存関係の確認
print("\n4. Python依存関係チェック:")
dependencies = {
    'openai': 'OpenAI API',
    'anthropic': 'Claude API',
    'pydub': '音声処理',
    'moviepy': '動画処理',
    'tqdm': '進捗表示',
    'chardet': 'エンコーディング検出',
    'dotenv': '.envファイル読み込み'
}

missing_deps = []
for module_name, description in dependencies.items():
    try:
        if module_name == 'dotenv':
            __import__('dotenv', fromlist=['load_dotenv'])
        else:
            __import__(module_name)
        print(f"   ✓ {module_name} ({description})")
    except ImportError:
        print(f"   ✗ {module_name} ({description})")
        missing_deps.append(module_name)

if missing_deps:
    print(f"\n   ⚠️  不足しているパッケージをインストールしてください:")
    print(f"   pip install {' '.join(missing_deps)}")

# FFmpegの確認
print("\n5. FFmpegチェック:")
import subprocess
try:
    result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True)
    if result.returncode == 0:
        version_line = result.stdout.split('\n')[0]
        print(f"   ✓ FFmpeg: インストール済み")
        print(f"   {version_line}")
    else:
        print("   ✗ FFmpeg: エラー")
except FileNotFoundError:
    print("   ✗ FFmpeg: 見つかりません")
    print("   ⚠️  FFmpegをインストールしてください:")
    print("   Ubuntu/Debian: sudo apt-get install ffmpeg")
    print("   macOS: brew install ffmpeg")
    print("   Windows: 公式サイトからダウンロード")

# 互換性モジュールの確認
print("\n6. 互換性モジュールチェック:")
try:
    from colab_local_compatibility import is_running_in_colab
    print("   ✓ colab_local_compatibility.py: 存在")
    print(f"   実行環境: {'Google Colab' if is_running_in_colab() else 'ローカル環境'}")
except ImportError:
    print("   ✗ colab_local_compatibility.py: 見つかりません")

# 総合評価
print("\n=== 総合評価 ===")
all_ok = True

if not openai_key or not anthropic_key:
    all_ok = False
    print("✗ APIキーの設定が必要です")

if not input_exists:
    all_ok = False
    print("✗ Inputフォルダの作成が必要です")

if missing_deps:
    all_ok = False
    print("✗ 不足しているPythonパッケージのインストールが必要です")

try:
    subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, check=True)
except:
    all_ok = False
    print("✗ FFmpegのインストールが必要です")

if all_ok:
    print("✓ すべての環境チェックに合格しました！")
    print("\nテストを開始できます:")
    print("  python audio_transcriber_202502.py")
    print("  または")
    print("  python audio_transcriber_parallel.py")
else:
    print("\n上記の問題を解決してから再度このスクリプトを実行してください。")

# 簡易テスト実行の提案
if all_ok and input_exists:
    files = list(Path('Input').iterdir())
    audio_video_files = [f for f in files if any(f.suffix.lower() == ext for ext in ['.m4a', '.aac', '.mp3', '.wav', '.mp4', '.avi', '.mov'])]
    
    if audio_video_files:
        print(f"\n{len(audio_video_files)}個の処理可能なファイルが見つかりました。")
        print("テストを開始しますか？ (y/n):", end=" ")
        # ユーザー入力は実際のスクリプト実行時に処理