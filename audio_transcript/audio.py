"""音声・動画ファイルのエンコードと分割（並列処理）。"""

import os
import concurrent.futures
from pathlib import Path
from typing import Tuple

from pydub import AudioSegment

from audio_transcript.audio_files import is_audio_file, is_video_file, is_encoded_audio_file
from audio_transcript.progress import ProgressManager
from audio_transcript.runtime import get_settings

# moviepyを別途インポート（新旧両方の構造に対応）
MOVIEPY_AVAILABLE = True
VideoFileClip = None
AudioFileClip = None
DEVNULL = None

try:
    # 新しいMoviePy構造を試す（2.x系）
    from moviepy.video.io.VideoFileClip import VideoFileClip
    from moviepy.audio.io.AudioFileClip import AudioFileClip
    try:
        from moviepy.tools import DEVNULL
    except ImportError:
        DEVNULL = open(os.devnull, 'w')
    print("MoviePy: 新しい構造で正常にインポートされました")
except ImportError as e1:
    print(f"新しいMoviePy構造でのインポートエラー: {e1}")
    try:
        # 古いMoviePy構造を試す（1.x系）
        from moviepy.editor import AudioFileClip, VideoFileClip
        try:
            from moviepy.tools import DEVNULL
        except ImportError:
            DEVNULL = open(os.devnull, 'w')
        print("MoviePy: 古い構造で正常にインポートされました")
    except ImportError as e2:
        print(f"注意: 両方のMoviePy構造でインポートエラー:")
        print(f"  新構造エラー: {e1}")
        print(f"  旧構造エラー: {e2}")
        print("動画ファイル処理はスキップされ、音声ファイルのみ処理されます。")
        MOVIEPY_AVAILABLE = False


def extract_audio_worker(args: Tuple[str, str, int]) -> Tuple[bool, str]:
    """音声抽出のワーカー関数（並列処理用）"""
    input_file, output_file, worker_id = args
    
    try:
        if is_audio_file(input_file):
            audio = AudioSegment.from_file(input_file)
            audio.export(output_file, format="mp3", bitrate="128k")
        elif is_video_file(input_file):
            if not MOVIEPY_AVAILABLE:
                raise ValueError(f"MoviePy is not available. Cannot process video file: {input_file}")
            
            with VideoFileClip(input_file) as video:
                if video.audio is None:
                    raise ValueError(f"No audio track found in video: {input_file}")

                # MoviePyの出力を抑制（logger=Noneで進捗バーを無効化）
                # 注: moviepy 2.x では write_audiofile の verbose 引数が廃止されたため渡さない
                video.audio.write_audiofile(
                    output_file,
                    bitrate="128k",
                    logger=None,
                    fps=44100
                )
        else:
            raise ValueError(f"Unsupported file format: {input_file}")
        
        return True, f"Worker-{worker_id}: ✓ {Path(output_file).name}"
    
    except Exception as e:
        return False, f"Worker-{worker_id}: ✗ {Path(input_file).name} - {str(e)}"


def process_files_parallel(input_directory, temp_directory):
    """並列処理による音声ファイル処理"""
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
        and not file_path.name.endswith("_encoded.mp3")
    ]

    if not files_to_process:
        print("処理対象のファイルが見つかりません。")
        return {"total": 0, "success": 0, "error": 0}

    print(f"並列処理開始: {len(files_to_process)}ファイル, {get_settings().max_workers}ワーカー")
    
    # 進捗管理を初期化
    progress_manager = ProgressManager(len(files_to_process))
    
    # 並列処理用のタスクリストを作成
    tasks = []
    for i, file_path in enumerate(files_to_process):
        output_file = temp_dir / f"{file_path.stem}_encoded.mp3"
        tasks.append((str(file_path), str(output_file), i + 1))
    
    processed_count = 0
    error_count = 0
    
    # ThreadPoolExecutorを使用して並列処理
    with concurrent.futures.ThreadPoolExecutor(max_workers=get_settings().max_workers) as executor:
        # タスクを投入
        future_to_task = {executor.submit(extract_audio_worker, task): task for task in tasks}
        
        # 結果を処理
        for future in concurrent.futures.as_completed(future_to_task):
            success, message = future.result()

            if success:
                processed_count += 1
            else:
                error_count += 1
                # 失敗理由を表示（握りつぶさない）
                print(f"\n{message}")

            progress_manager.update_progress(success)
    
    progress_manager.finish()
    
    return {
        "total": len(files_to_process),
        "success": processed_count,
        "error": error_count
    }


def convert_and_split_audio_worker(args: Tuple[str, str, int, int]) -> Tuple[bool, str]:
    """音声分割のワーカー関数（並列処理用）"""
    input_file, output_directory, segment_length_ms, overlap_ms = args
    
    try:
        audio = AudioSegment.from_file(input_file)
        file_length_ms = len(audio)
        segment_count = 1
        start_time = 0
        end_time = segment_length_ms

        base_filename, _ = os.path.splitext(os.path.basename(input_file))
        base_filename = base_filename.replace('_encoded', '')

        segments_created = []

        if file_length_ms <= segment_length_ms:
            output_file = os.path.join(output_directory, f"split_{base_filename}_1.mp3")
            audio.export(output_file, format="mp3", bitrate="128k")
            segments_created.append(output_file)
        else:
            while start_time < file_length_ms:
                segment = audio[start_time:end_time]
                output_file = os.path.join(output_directory, f"split_{base_filename}_{segment_count}.mp3")
                segment.export(output_file, format="mp3", bitrate="128k")
                segments_created.append(output_file)

                start_time += segment_length_ms - overlap_ms
                end_time = start_time + segment_length_ms
                segment_count += 1

        return True, f"✓ {base_filename}: {len(segments_created)}セグメント作成"

    except Exception as e:
        return False, f"✗ {input_file}: {str(e)}"


def process_audio_files_parallel(temp_directory, segment_length_ms, overlap_ms):
    """並列処理による音声ファイル分割"""
    encoded_files = [
        os.path.join(temp_directory, filename)
        for filename in os.listdir(temp_directory)
        if is_encoded_audio_file(filename)
    ]
    
    if not encoded_files:
        print("エンコードされた音声ファイルが見つかりません。")
        return
    
    print(f"音声分割開始: {len(encoded_files)}ファイル, {get_settings().max_workers}ワーカー")
    
    # 進捗管理を初期化
    progress_manager = ProgressManager(len(encoded_files))
    
    # 並列処理用のタスクリストを作成
    tasks = [(file_path, temp_directory, segment_length_ms, overlap_ms) for file_path in encoded_files]
    
    processed_count = 0
    error_count = 0
    
    # ProcessPoolExecutorを使用して並列処理
    with concurrent.futures.ProcessPoolExecutor(max_workers=get_settings().max_workers) as executor:
        # タスクを投入
        future_to_task = {executor.submit(convert_and_split_audio_worker, task): task for task in tasks}
        
        # 結果を処理
        for future in concurrent.futures.as_completed(future_to_task):
            success, message = future.result()

            if success:
                processed_count += 1
            else:
                error_count += 1
                # 失敗理由を表示（握りつぶさない）
                print(f"\n{message}")

            progress_manager.update_progress(success)
    
    progress_manager.finish()
