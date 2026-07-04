"""VTT形式の解析とタイムスタンプ変換。"""

import re
from datetime import datetime
from typing import List

from .japanese import TranscriptItem


def parse_vtt_to_transcript_items(vtt_content: str) -> List[TranscriptItem]:
    """VTT形式のコンテンツをTranscriptItemのリストに変換"""
    lines = vtt_content.strip().split('\n')
    items = []

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # タイムスタンプ行を検出
        if ' --> ' in line:
            timestamp_match = re.match(r'(\d{2}:\d{2}:\d{2}\.\d{3}) --> (\d{2}:\d{2}:\d{2}\.\d{3})', line)
            if timestamp_match:
                start_time, end_time = timestamp_match.groups()

                # 次の行がテキスト内容
                i += 1
                if i < len(lines):
                    text_content = lines[i].strip()

                    if text_content:  # 空のテキストでない場合
                        # タイムスタンプを秒に変換
                        start_seconds = _timestamp_to_seconds(start_time)

                        # ISO形式のタイムスタンプに変換
                        timestamp_iso = datetime.fromtimestamp(start_seconds).isoformat() + 'Z'

                        item = TranscriptItem(
                            id=len(items) + 1,
                            time=start_time[:8],  # HH:MM:SS部分のみ
                            timestamp=timestamp_iso,
                            text=text_content,  # VTTから抽出した純粋なテキスト（タイムスタンプなし）
                            marked=False
                        )
                        items.append(item)

        i += 1

    return items


def _timestamp_to_seconds(timestamp_str: str) -> float:
    """HH:MM:SS.mmm形式のタイムスタンプを秒に変換"""
    parts = timestamp_str.split(':')
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds_parts = parts[2].split('.')
    seconds = int(seconds_parts[0])
    milliseconds = int(seconds_parts[1]) if len(seconds_parts) > 1 else 0

    total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000.0
    return total_seconds


def find_timecode_splits(lines, interval=600):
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
