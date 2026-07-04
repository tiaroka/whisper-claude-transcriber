#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ユーティリティモジュール

このモジュールは音声文字起こしシステム全体で使用される共通のユーティリティ関数を提供します。
ファイル操作、エンコーディング検出、ソート関数などの汎用的な機能を含みます。
"""

import os
import re
import chardet
from pathlib import Path
from config import SUPPORTED_AUDIO_FORMATS, SUPPORTED_VIDEO_FORMATS, ENCODED_SUFFIX

def natural_sort_key(s):
    """
    自然順ソートのためのキー関数。
    数字を含む文字列を人間が期待する順序でソートするために使用します。
    
    Args:
        s (str): ソートする文字列
        
    Returns:
        list: ソートキーのリスト
    """
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', s)]

def detect_encoding(file_path):
    """
    ファイルのエンコーディングを検出します。
    
    Args:
        file_path (str): エンコーディングを検出するファイルのパス
        
    Returns:
        tuple: (エンコーディング, 信頼度)
    """
    with open(file_path, "rb") as f:
        raw_data = f.read()
        result = chardet.detect(raw_data)
        return result['encoding'], result['confidence']

def read_file_with_auto_encoding(file_path):
    """
    自動的にエンコーディングを検出してファイルを読み込みます。
    検出に失敗した場合はUTF-8で読み込みを試みます。
    
    Args:
        file_path (str): 読み込むファイルのパス
        
    Returns:
        str: ファイルの内容
    """
    encoding, confidence = detect_encoding(file_path)
    print(f"Detected encoding for {os.path.basename(file_path)}: {encoding} (confidence: {confidence})")
    
    try:
        with open(file_path, "r", encoding=encoding) as file:
            return file.read()
    except UnicodeDecodeError as e:
        print(f"Error decoding {file_path} with {encoding}: {e}")
        print("Trying with 'utf-8' and error replacement...")
        with open(file_path, "r", encoding="utf-8", errors="replace") as file:
            return file.read()

def read_lines_with_auto_encoding(file_path):
    """
    自動的にエンコーディングを検出してファイルを行ごとに読み込みます。
    検出に失敗した場合はUTF-8で読み込みを試みます。
    
    Args:
        file_path (str): 読み込むファイルのパス
        
    Returns:
        list: ファイルの行のリスト
    """
    encoding, confidence = detect_encoding(file_path)
    print(f"Detected encoding for {os.path.basename(file_path)}: {encoding} (confidence: {confidence})")
    
    try:
        with open(file_path, "r", encoding=encoding) as file:
            return file.readlines()
    except UnicodeDecodeError as e:
        print(f"Error decoding {file_path} with {encoding}: {e}")
        print("Trying with 'utf-8' and error replacement...")
        with open(file_path, "r", encoding="utf-8", errors="replace") as file:
            return file.readlines()

def is_audio_file(filename):
    """
    指定されたファイルが音声ファイルかどうかを判定します。
    
    Args:
        filename (str): 判定するファイル名
        
    Returns:
        bool: 音声ファイルの場合はTrue、それ以外はFalse
    """
    return any(filename.lower().endswith(ext) for ext in SUPPORTED_AUDIO_FORMATS)

def is_video_file(filename):
    """
    指定されたファイルが動画ファイルかどうかを判定します。
    
    Args:
        filename (str): 判定するファイル名
        
    Returns:
        bool: 動画ファイルの場合はTrue、それ以外はFalse
    """
    return any(filename.lower().endswith(ext) for ext in SUPPORTED_VIDEO_FORMATS)

def is_encoded_audio_file(filename):
    """
    指定されたファイルがエンコードされた音声ファイルかどうかを判定します。
    
    Args:
        filename (str): 判定するファイル名
        
    Returns:
        bool: エンコードされた音声ファイルの場合はTrue、それ以外はFalse
    """
    return filename.endswith(ENCODED_SUFFIX)

def ensure_directory_exists(directory_path):
    """
    指定されたディレクトリが存在することを確認し、存在しない場合は作成します。
    
    Args:
        directory_path (str): 確認または作成するディレクトリのパス
        
    Returns:
        str: ディレクトリのパス
    """
    os.makedirs(directory_path, exist_ok=True)
    return directory_path
