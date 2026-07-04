#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
文字起こしモジュール

このモジュールはOpenAIのWhisperモデルを使用して音声ファイルをテキストに変換する機能を提供します。
AudioTranscriberクラスを中心に、音声ファイルの文字起こしと結果の保存を行います。
"""

import os
from pathlib import Path
from openai import OpenAI

from config import (
    WHISPER_MODEL,
    WHISPER_RESPONSE_FORMAT,
    SPLIT_PREFIX
)
from audio_processing import TempDirectoryManager
from utils import read_file_with_auto_encoding, natural_sort_key

class AudioTranscriber:
    """
    音声ファイルを文字起こしするクラス。
    OpenAIのWhisperモデルを使用して音声をテキストに変換します。
    """
    
    def __init__(self, input_directory, output_directory, input_temp_directory, output_temp_directory, output_prefix=SPLIT_PREFIX):
        """
        AudioTranscriberを初期化します。
        
        Args:
            input_directory (str): 入力ディレクトリのパス
            output_directory (str): 出力ディレクトリのパス
            input_temp_directory (str): 入力用一時ディレクトリのパス
            output_temp_directory (str): 出力用一時ディレクトリのパス
            output_prefix (str, optional): 出力ファイルの接頭辞
        """
        self.input_directory = input_directory
        self.output_directory = output_directory
        self.input_temp_directory = input_temp_directory
        self.output_temp_directory = output_temp_directory
        self.output_prefix = output_prefix
        self.client = OpenAI()
    
    def process_files(self):
        """
        入力ディレクトリ内の全ての対象ファイルを処理します。
        """
        files_in_directory = os.listdir(self.input_temp_directory)
        target_files = [f for f in files_in_directory if f.startswith(self.output_prefix)]

        for fname in target_files:
            self.process_file(fname)

    def process_file(self, fname):
        """
        単一のファイルを処理します。
        
        Args:
            fname (str): 処理するファイル名
        """
        output_txt_file = os.path.join(self.output_temp_directory, fname.replace(".mp3", ".txt"))

        if os.path.exists(output_txt_file):
            print(f"File '{output_txt_file}' already exists. Skipping.")
            return

        full_path = os.path.join(self.input_temp_directory, fname)
        print(f"Processing file: {full_path}")

        self.transcribe_audio(full_path, output_txt_file)

    def transcribe_audio(self, audio_file_path, output_txt_file):
        """
        音声ファイルを文字起こしします。
        
        Args:
            audio_file_path (str): 音声ファイルのパス
            output_txt_file (str): 出力テキストファイルのパス
        """
        try:
            with open(audio_file_path, "rb") as audio_file:
                response = self.client.audio.transcriptions.create(
                    file=audio_file,
                    model=WHISPER_MODEL,
                    response_format=WHISPER_RESPONSE_FORMAT,
                    # language="ja"  # 英語で出力されてしまう場合に明示的に指定
                )

            # 文字起こし結果をテキストファイルに保存
            transcribed_text = response  # レスポンスをそのまま使用
            with open(output_txt_file, "w", encoding="utf-8") as f:
                f.write(transcribed_text)

            print(f"Exported transcript to {output_txt_file}")
        except Exception as e:
            print(f"Error transcribing {audio_file_path}: {str(e)}")

def find_timecode_splits(lines, interval=600):
    """
    タイムコードに基づいてテキストを分割するポイントを見つけます。
    
    Args:
        lines (list): テキスト行のリスト
        interval (int, optional): 分割間隔（秒）
        
    Returns:
        list: 分割ポイントのインデックスのリスト
    """
    import re
    timecode_pattern = re.compile(r'(\d{2}):(\d{2}):(\d{2})\.\d{3} -->')
    splits = []
    last_split_second = 0

    for i, line in enumerate(lines):
        match = timecode_pattern.match(line)
        if match:
            hours, minutes, seconds = map(int, match.groups())
            current_seconds = hours * 3600 + minutes * 60 + seconds
            if current_seconds >= last_split_second + interval:
                splits.append(i)
                last_split_second = current_seconds
    return splits

def split_text_file(file_path):
    """
    テキストファイルをタイムコードに基づいて分割します。
    
    Args:
        file_path (str): 分割するファイルのパス
        
    Returns:
        list: 分割されたテキスト部分のリスト
    """
    lines = read_file_with_auto_encoding(file_path).splitlines()
    
    split_points = find_timecode_splits(lines)
    parts = []
    start = 0

    for split_point in split_points:
        parts.append(lines[start:split_point])
        start = split_point
    if start < len(lines):
        parts.append(lines[start:])

    return parts

def split_text_files_by_timecode(directory):
    """
    ディレクトリ内のテキストファイルをタイムコードに基づいて分割します。
    
    Args:
        directory (str): 処理するディレクトリのパス
    """
    for filename in os.listdir(directory):
        if filename.endswith(".txt") and not filename.endswith("_part_1.txt"):  # 既に分割されたファイルを除外
            file_path = os.path.join(directory, filename)
            parts = split_text_file(file_path)
            for index, part in enumerate(parts):
                part_filename = f"{os.path.splitext(filename)[0]}_part_{index + 1}.txt"
                part_path = os.path.join(directory, part_filename)
                with open(part_path, 'w', encoding='utf-8') as f:
                    f.writelines([line + '\n' for line in part])
                print(f"File {filename} split into {part_filename}")

def concatenate_transcripts(output_directory, output_prefix):
    """
    出力ディレクトリ内の文字起こし結果を結合します。
    
    Args:
        output_directory (str): 出力ディレクトリのパス
        output_prefix (str): 出力ファイルの接頭辞
    """
    # TempDirectoryManagerのインスタンスを作成
    temp_manager = TempDirectoryManager(output_directory)

    # 最新の一時ディレクトリを取得
    latest_temp_dir = temp_manager.find_latest_temp_directory()

    if not latest_temp_dir:
        print("No temporary directory found in the output directory.")
        return

    print(f"Using latest temporary directory: {latest_temp_dir}")

    # 最新の一時ディレクトリ内のファイルをリストアップ
    files_in_directory = os.listdir(latest_temp_dir)
    target_files = [f for f in files_in_directory if f.startswith(output_prefix) and f.endswith(".txt")]

    if not target_files:
        print(f"No files with prefix '{output_prefix}' found in the temporary directory.")
        return

    # 自然順でソート
    target_files.sort(key=natural_sort_key)

    # 出力ファイル名の生成
    base_filename = "_".join(target_files[0].split("_")[1:-1])
    output_txt_file = os.path.join(output_directory, f"{base_filename}_full.txt")

    # ファイルの結合
    with open(output_txt_file, "w", encoding="utf-8") as outfile:
        for fname in target_files:
            full_path = os.path.join(latest_temp_dir, fname)
            print(f"Concatenating file: {fname}")  # 処理中のファイル名を表示
            
            content = read_file_with_auto_encoding(full_path)
            outfile.write(content)
            outfile.write("\n\n")  # ファイル間に空行を追加

    print(f"Exported concatenated transcript to {output_txt_file}")

def run_transcription(base_input_dir, base_output_dir):
    """
    音声からテキストへの変換処理を実行します。
    
    Args:
        base_input_dir (str): 入力ディレクトリのパス
        base_output_dir (str): 出力ディレクトリのパス
        
    Returns:
        str: 処理に使用した出力用一時ディレクトリのパス
    """
    print("=== 音声からテキストへの変換を開始します ===")
    
    output_prefix = SPLIT_PREFIX
    
    # Input用の一時ディレクトリを取得（既に作成されていると仮定）
    input_temp_manager = TempDirectoryManager(base_input_dir)
    input_temp_directory = input_temp_manager.get_or_create_temp_directory()
    
    # Output用の新しい一時ディレクトリを作成
    output_temp_manager = TempDirectoryManager(base_output_dir)
    output_temp_directory = output_temp_manager.create_temp_directory()
    
    try:
        transcriber = AudioTranscriber(base_input_dir, base_output_dir, input_temp_directory, output_temp_directory, output_prefix)
        transcriber.process_files()
        print("全てのファイルの処理が完了しました。")
        print(f"文字起こし結果は {output_temp_directory} に保存されています。")
        
        # 文字起こし結果の結合
        concatenate_transcripts(base_output_dir, output_prefix)
        
        # 文字起こし結果の分割
        temp_dir = output_temp_manager.get_or_create_temp_directory()
        split_text_files_by_timecode(temp_dir)
        
        return output_temp_directory
        
    except Exception as e:
        print(f"処理中にエラーが発生しました: {str(e)}")
        return None
