#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
設定モジュール

このモジュールは音声文字起こしシステムで使用される定数、設定値、特記事項を定義します。
システム全体で共通して使用される値をここに集約することで、一貫性を保ち、変更を容易にします。
"""

# サポートされる音声・動画フォーマット
SUPPORTED_AUDIO_FORMATS = ['.m4a', '.aac', '.mp3', '.wav']
SUPPORTED_VIDEO_FORMATS = ['.mp4', '.avi', '.mov']

# 音声分割設定
DEFAULT_SEGMENT_LENGTH_MS = 25 * 60 * 1000  # 25分
DEFAULT_OVERLAP_MS = 30 * 1000  # 30秒

# 一時ディレクトリ設定
TEMP_DIR_PREFIX = "tmp_whisper_"

# 出力ファイル設定
ENCODED_SUFFIX = "_encoded.mp3"
SPLIT_PREFIX = "split_"
CORRECTED_PREFIX = "corrected_"
MERGED_PREFIX = "merged_"

# Whisper設定
WHISPER_MODEL = "whisper-1"
WHISPER_RESPONSE_FORMAT = "vtt"  # text, jsonも指定可能
# WHISPER_LANGUAGE = "ja"  # 英語で出力されてしまう場合に明示的に指定

# Claude設定
CLAUDE_MODEL = "claude-3-opus-20240229"
CLAUDE_MAX_TOKENS = 4096
CLAUDE_TEMPERATURE = 0.0

# 特記事項の設定（プロジェクトごとに変更）
SPECIAL_NOTES = """
- 特にありません。
- 数値やデータは正確に転記
"""

# Claude用システムプロンプト
def get_claude_system_prompt():
    """Claude用のシステムプロンプトを生成して返します。"""
    special_notes = SPECIAL_NOTES.strip() if SPECIAL_NOTES.strip() else "特にありません"
    
    return (
        "あなたはプロの文字起こし者です。WEBVTT形式の字幕ファイルを、以下のルールに従って厳密に文字起こしを行ってください：\n\n"
        "1. 絶対に守るべき規則:\n"
        "- 各発言は独立した段落として扱い、複数の発言を結合しない\n"
        "- 発言者の言葉を一字一句そのまま書き起こす\n"
        "- 文脈による補足や説明は一切加えない\n"
        "- 話者の言葉遣いや口調をそのまま維持する\n"
        "2. 書き起こし形式:\n"
        "- 各発言の最後に時刻情報を (開始時刻 - 終了時刻) の形式で付ける\n"
        "- 誤字脱字の修正のみ可能\n"
        "- 複数の発言をまとめたり要約したりしない\n\n"
        f"3. 特記事項:\n{special_notes}\n\n"
        "入力されたWEBVTT形式の字幕ファイルを、上記ルールに従って1発言ずつ忠実に書き起こしてください。"
    )
