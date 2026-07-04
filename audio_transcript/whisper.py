"""OpenAI Whisper による並列文字起こしとタイムスタンプ補正。"""

import os
import re
import json
import time
import concurrent.futures
from pathlib import Path
from typing import Tuple

from audio_transcript.clients import create_openai_client
from audio_transcript.progress import ProgressManager
from audio_transcript.runtime import get_settings


class ParallelAudioTranscriber:
    """並列処理対応音声文字起こしクラス"""
    
    def __init__(self, input_directory, output_directory, input_temp_directory, output_temp_directory, output_prefix):
        self.input_directory = input_directory
        self.output_directory = output_directory
        self.input_temp_directory = input_temp_directory
        self.output_temp_directory = output_temp_directory
        self.output_prefix = output_prefix
        self.max_workers = get_settings().transcription_workers
        # VTT形式で統一
        self.language = get_settings().config.get("language", "ja")  # 言語設定を取得
    
    def transcribe_audio_worker(self, args: Tuple[str, str]) -> Tuple[bool, str]:
        """文字起こしのワーカー関数"""
        audio_file_path, output_file = args
        
        try:
            # OpenAIクライアントをワーカー内で初期化（スレッドセーフ）
            # タイムアウトを600秒に設定（大きなファイルの処理用）
            client = create_openai_client(timeout=600.0)
            
            # ファイル名からメタデータを取得
            filename = os.path.basename(audio_file_path)
            segment_metadata = self.get_segment_metadata(filename)
            
            with open(audio_file_path, "rb") as audio_file:
                # VTT形式で文字起こし
                language_param = None if self.language == "auto" else self.language
                response = client.audio.transcriptions.create(
                    file=audio_file,
                    model="whisper-1",
                    response_format="vtt",
                    language=language_param
                )
                
                # VTT形式でタイムスタンプ補正を適用
                corrected_vtt = self.correct_timestamps_in_vtt(response, segment_metadata)
                
                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(corrected_vtt)

            return True, f"✓ {Path(output_file).name}"
        
        except Exception as e:
            return False, f"✗ {Path(audio_file_path).name}: {str(e)}"
    
    def get_segment_metadata(self, filename):
        """ファイル名からセグメントメタデータを取得"""
        # split_filename_1.mp3 -> filename_metadata.json
        base_name = filename.replace('.mp3', '').replace('split_', '')
        # ファイル名から番号を除去
        import re
        match = re.match(r'(.+?)_(\d+)$', base_name)
        if match:
            original_name = match.group(1)
            segment_num = int(match.group(2))
            
            metadata_file = os.path.join(self.input_temp_directory, f"{original_name}_metadata.json")
            
            if os.path.exists(metadata_file):
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                
                # 該当するセグメントの情報を取得
                for segment in metadata['segments']:
                    if segment['segment_number'] == segment_num:
                        return segment
        
        # メタデータが見つからない場合はNoneを返す
        return None
    
    def correct_timestamps_in_vtt(self, vtt_content, segment_metadata):
        """VTT形式のタイムスタンプを補正"""
        if segment_metadata is None:
            return vtt_content
        
        try:
            offset_seconds = segment_metadata['start_time_seconds']
            lines = vtt_content.split('\n')
            corrected_lines = []
            
            for line in lines:
                # タイムスタンプ行を検出: 00:01:23.456 --> 00:02:34.567
                if ' --> ' in line:
                    timestamp_match = re.match(r'(\d{2}:\d{2}:\d{2}\.\d{3}) --> (\d{2}:\d{2}:\d{2}\.\d{3})', line)
                    if timestamp_match:
                        start_time_str, end_time_str = timestamp_match.groups()
                        
                        # タイムスタンプを秒に変換
                        start_seconds = self._timestamp_to_seconds(start_time_str)
                        end_seconds = self._timestamp_to_seconds(end_time_str)
                        
                        # オフセットを適用
                        corrected_start = start_seconds + offset_seconds
                        corrected_end = end_seconds + offset_seconds
                        
                        # 補正されたタイムスタンプを文字列に戻す
                        corrected_start_str = self._seconds_to_timestamp(corrected_start)
                        corrected_end_str = self._seconds_to_timestamp(corrected_end)
                        
                        corrected_line = f"{corrected_start_str} --> {corrected_end_str}"
                        corrected_lines.append(corrected_line)
                    else:
                        corrected_lines.append(line)
                else:
                    corrected_lines.append(line)
            
            return '\n'.join(corrected_lines)
            
        except Exception as e:
            print(f"VTTタイムスタンプ補正エラー: {str(e)}")
            return vtt_content
    
    def _timestamp_to_seconds(self, timestamp_str):
        """HH:MM:SS.mmm形式のタイムスタンプを秒に変換"""
        parts = timestamp_str.split(':')
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds_parts = parts[2].split('.')
        seconds = int(seconds_parts[0])
        milliseconds = int(seconds_parts[1]) if len(seconds_parts) > 1 else 0
        
        total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000.0
        return total_seconds
    
    def _seconds_to_timestamp(self, total_seconds):
        """秒をHH:MM:SS.mmm形式のタイムスタンプに変換"""
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = int(total_seconds % 60)
        milliseconds = int((total_seconds % 1) * 1000)
        
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"

    def process_files_parallel(self):
        """並列処理による文字起こし実行"""
        files_in_directory = os.listdir(self.input_temp_directory)
        target_files = [f for f in files_in_directory if f.startswith(self.output_prefix)]
        
        if not target_files:
            print("処理対象の音声ファイルが見つかりません。")
            return
        
        # 既に処理済みのファイルを除外
        tasks = []
        for fname in target_files:
            # VTT形式で.txtファイルを出力
            output_file = os.path.join(self.output_temp_directory, fname.replace(".mp3", ".txt"))
            if not os.path.exists(output_file):
                full_path = os.path.join(self.input_temp_directory, fname)
                tasks.append((full_path, output_file))
        
        if not tasks:
            print("全てのファイルが既に処理済みです。")
            return
        
        print(f"並列文字起こし開始: {len(tasks)}ファイル, {self.max_workers}ワーカー")
        
        # 進捗管理を初期化
        progress_manager = ProgressManager(len(tasks))
        
        processed_count = 0
        error_count = 0
        
        # ThreadPoolExecutorを使用して並列処理（API制限を考慮）
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # タスクを投入
            future_to_task = {executor.submit(self.transcribe_audio_worker, task): task for task in tasks}
            
            # 結果を処理
            for future in concurrent.futures.as_completed(future_to_task):
                success, message = future.result()
                
                if success:
                    processed_count += 1
                else:
                    error_count += 1
                
                progress_manager.update_progress(success)
                
                # API制限を考慮して少し待機
                time.sleep(0.1)
        
        progress_manager.finish()
