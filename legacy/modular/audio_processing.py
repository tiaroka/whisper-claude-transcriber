#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
音声処理モジュール

このモジュールは音声ファイルの変換・分割処理を担当します。
TempDirectoryManagerクラスによる一時ディレクトリの管理や、
音声・動画ファイルの検出、変換、分割などの機能を提供します。
"""

import os
import sys
import time
import shutil
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
from moviepy.editor import AudioFileClip, VideoFileClip
from moviepy.tools import DEVNULL

from config import (
    SUPPORTED_AUDIO_FORMATS, 
    SUPPORTED_VIDEO_FORMATS, 
    ENCODED_SUFFIX,
    TEMP_DIR_PREFIX,
    DEFAULT_SEGMENT_LENGTH_MS,
    DEFAULT_OVERLAP_MS
)
from utils import is_audio_file, is_video_file, is_encoded_audio_file

class TempDirectoryManager:
    """
    一時ディレクトリを管理するクラス。
    音声処理の過程で生成される一時ファイルを保存するディレクトリを作成・管理します。
    """
    
    def __init__(self, base_dir, prefix=TEMP_DIR_PREFIX):
        """
        TempDirectoryManagerを初期化します。
        
        Args:
            base_dir (str): 一時ディレクトリを作成する基準ディレクトリ
            prefix (str, optional): 一時ディレクトリの接頭辞
        """
        self.base_dir = base_dir
        self.prefix = prefix
        self.current_temp_dir = None

    def get_temp_directory(self):
        """
        現在の一時ディレクトリを取得します。
        存在しない場合は None を返します。
        
        Returns:
            str or None: 現在の一時ディレクトリのパス、または None
        """
        return self.current_temp_dir

    def find_latest_temp_directory(self):
        """
        最新の一時ディレクトリを検索して返します。
        見つからない場合は None を返します。
        
        Returns:
            str or None: 最新の一時ディレクトリのパス、または None
        """
        temp_dirs = [d for d in os.listdir(self.base_dir) if d.startswith(self.prefix)]
        if not temp_dirs:
            return None
        latest_dir = max(temp_dirs, key=lambda x: os.path.getctime(os.path.join(self.base_dir, x)))
        return os.path.join(self.base_dir, latest_dir)

    def create_temp_directory(self):
        """
        新しい一時ディレクトリを作成します。
        
        Returns:
            str: 作成された一時ディレクトリのパス
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        temp_dir_name = f"{self.prefix}{timestamp}"
        temp_dir_path = os.path.join(self.base_dir, temp_dir_name)
        os.makedirs(temp_dir_path, exist_ok=True)
        self.current_temp_dir = temp_dir_path
        return temp_dir_path

    def get_or_create_temp_directory(self):
        """
        一時ディレクトリを取得または作成します。
        1. 現在の一時ディレクトリがある場合はそれを返します。
        2. なければ最新の一時ディレクトリを検索して返します。
        3. 見つからなければ新しい一時ディレクトリを作成して返します。
        
        Returns:
            str: 一時ディレクトリのパス
        """
        if self.current_temp_dir and os.path.exists(self.current_temp_dir):
            return self.current_temp_dir

        latest_dir = self.find_latest_temp_directory()
        if latest_dir:
            self.current_temp_dir = latest_dir
            return latest_dir

        return self.create_temp_directory()

    def clear_all_temp_directories(self):
        """
        全ての一時ディレクトリを削除します。
        """
        temp_dirs = [d for d in os.listdir(self.base_dir) if d.startswith(self.prefix)]
        for dir_name in temp_dirs:
            dir_path = os.path.join(self.base_dir, dir_name)
            try:
                shutil.rmtree(dir_path)
                print(f"Removed temporary directory: {dir_path}")
            except Exception as e:
                print(f"Error removing directory {dir_path}: {str(e)}")

        self.current_temp_dir = None
        print("All temporary directories have been cleared.")

def extract_audio(input_file, output_file, pbar=None):
    """
    音声または動画ファイルからオーディオを抽出しエンコードします。
    
    Args:
        input_file (str): 入力ファイルのパス
        output_file (str): 出力ファイルのパス
        pbar (tqdm, optional): 進捗バーオブジェクト
        
    Returns:
        bool: 処理が成功した場合はTrue、失敗した場合はFalse
    """
    try:
        if pbar:
            pbar.clear()

        if is_audio_file(input_file):
            audio = AudioSegment.from_file(input_file)
            audio.export(output_file, format="mp3", bitrate="128k")
        elif is_video_file(input_file):
            with VideoFileClip(input_file) as video:
                if video.audio is None:
                    raise ValueError(f"No audio track found in video: {input_file}")

                # 進捗表示を1行にまとめる
                filename = Path(input_file).name
                sys.stdout.write(f"\rProcessing: {filename}")
                sys.stdout.flush()

                # MoviePyの出力を完全に抑制
                original_stdout = sys.stdout
                sys.stdout = DEVNULL

                try:
                    video.audio.write_audiofile(
                        output_file,
                        bitrate="128k",
                        verbose=False,
                        logger=None,
                        fps=44100
                    )
                finally:
                    # 標準出力を元に戻す
                    sys.stdout = original_stdout
                    sys.stdout.write("\r" + " " * (12 + len(filename)) + "\r")
                    sys.stdout.flush()

        else:
            raise ValueError(f"Unsupported file format: {input_file}")

        if pbar:
            pbar.write(f"✓ Completed: {Path(output_file).name}")
        return True

    except Exception as e:
        error_msg = f"Error processing file {input_file}: {str(e)}"
        if pbar:
            pbar.write(f"✗ {error_msg}")
        else:
            print(error_msg)
        return False

def process_files(input_directory, temp_directory):
    """
    指定されたディレクトリ内のファイルを処理し、一時ディレクトリに出力します。
    
    Args:
        input_directory (str): 入力ディレクトリのパス
        temp_directory (str): 出力する一時ディレクトリのパス
        
    Returns:
        dict: 処理結果の統計情報
    """
    input_dir = Path(input_directory)
    temp_dir = Path(temp_directory)

    if not input_dir.exists():
        raise NotADirectoryError(f"Input directory does not exist: {input_directory}")

    # 処理対象ファイルのリストを作成
    files_to_process = [
        file_path
        for file_path in input_dir.iterdir()
        if file_path.is_file()
        and (is_audio_file(file_path.name) or is_video_file(file_path.name))
        and not file_path.name.endswith(ENCODED_SUFFIX)
    ]

    # 処理状況の追跡用カウンター
    processed_count = 0
    error_count = 0

    # tqdmで進捗バーを表示しながら処理
    with tqdm(files_to_process, desc="Overall Progress") as pbar:
        for file_path in pbar:
            output_file = temp_dir / f"{file_path.stem}{ENCODED_SUFFIX}"

            # ファイル名を進捗バーの説明として表示
            pbar.set_description(f"Processing {file_path.name}")

            # 進捗バーオブジェクトを渡して処理
            if extract_audio(str(file_path), str(output_file), pbar):
                processed_count += 1
            else:
                error_count += 1

            # 少し待って MoviePy のログが表示される時間を確保
            time.sleep(0.1)

    # 最終結果の表示
    print("\n処理結果サマリー:")
    print(f"処理対象ファイル数: {len(files_to_process)}")
    print(f"正常に処理されたファイル: {processed_count}")
    print(f"エラーが発生したファイル: {error_count}")

    return {
        "total": len(files_to_process),
        "success": processed_count,
        "error": error_count
    }

def convert_and_split_audio(input_file, output_directory, segment_length_ms=DEFAULT_SEGMENT_LENGTH_MS, overlap_ms=DEFAULT_OVERLAP_MS):
    """
    音声ファイルを指定された長さに分割します。
    
    Args:
        input_file (str): 入力ファイルのパス
        output_directory (str): 出力ディレクトリのパス
        segment_length_ms (int, optional): セグメントの長さ（ミリ秒）
        overlap_ms (int, optional): オーバーラップの長さ（ミリ秒）
    """
    try:
        audio = AudioSegment.from_file(input_file)
        file_length_ms = len(audio)
        segment_count = 1
        start_time = 0
        end_time = segment_length_ms

        base_filename, _ = os.path.splitext(os.path.basename(input_file))
        base_filename = base_filename.replace('_encoded', '')

        if file_length_ms <= segment_length_ms:
            output_file = os.path.join(output_directory, f"split_{base_filename}_1.mp3")
            audio.export(output_file, format="mp3", bitrate="128k")
            print(f"Exported {output_file}")
        else:
            while start_time < file_length_ms:
                segment = audio[start_time:end_time]
                output_file = os.path.join(output_directory, f"split_{base_filename}_{segment_count}.mp3")
                segment.export(output_file, format="mp3", bitrate="128k")
                print(f"Exported {output_file}")

                start_time += segment_length_ms - overlap_ms
                end_time = start_time + segment_length_ms
                segment_count += 1

    except CouldntDecodeError as e:
        print(f"Error processing {input_file}: {e}")
    except FileNotFoundError as e:
        print(f"File not found: {e}")

def process_audio_files(temp_directory, segment_length_ms=DEFAULT_SEGMENT_LENGTH_MS, overlap_ms=DEFAULT_OVERLAP_MS):
    """
    一時ディレクトリ内のエンコードされたオーディオファイルを処理します。
    
    Args:
        temp_directory (str): 一時ディレクトリのパス
        segment_length_ms (int, optional): セグメントの長さ（ミリ秒）
        overlap_ms (int, optional): オーバーラップの長さ（ミリ秒）
    """
    for filename in os.listdir(temp_directory):
        if is_encoded_audio_file(filename):
            input_file = os.path.join(temp_directory, filename)
            convert_and_split_audio(input_file, temp_directory, segment_length_ms, overlap_ms)
        else:
            print(f"Skipping non-encoded file: {filename}")

def run_audio_conversion(base_input_dir, base_output_dir):
    """
    音声ファイルをエンコードして分割する処理を実行します。
    
    Args:
        base_input_dir (str): 入力ディレクトリのパス
        base_output_dir (str): 出力ディレクトリのパス
        
    Returns:
        str: 処理に使用した一時ディレクトリのパス
    """
    print("=== 音声ファイルのエンコードと分割を開始します ===")
    
    # 一時ディレクトリのクリーンアップ
    manager = TempDirectoryManager(base_input_dir)
    manager.clear_all_temp_directories()
    
    manager = TempDirectoryManager(base_output_dir)
    manager.clear_all_temp_directories()
    
    # TempDirectoryManagerのインスタンスを作成
    temp_manager = TempDirectoryManager(base_input_dir)
    
    try:
        # 一時ディレクトリを取得または作成
        temp_directory = temp_manager.get_or_create_temp_directory()
        print(f"使用する一時ディレクトリ: {temp_directory}")
        
        # ファイルの処理
        results = process_files(base_input_dir, temp_directory)
        print("\n全てのファイルの処理が完了しました。")
        print(f"エンコードされたファイルは {temp_directory} に保存されています。")
        
        # 音声ファイルの分割
        segment_length_ms = DEFAULT_SEGMENT_LENGTH_MS
        overlap_ms = DEFAULT_OVERLAP_MS
        
        process_audio_files(temp_directory, segment_length_ms, overlap_ms)
        print("全ての分割ファイルの処理が完了しました。")
        
        return temp_directory
        
    except Exception as e:
        print(f"処理中にエラーが発生しました: {str(e)}")
        return None
