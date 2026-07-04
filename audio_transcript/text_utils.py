"""文字起こしテキストの結合・分割・タイムスタンプ整形。"""

import os
import re

import chardet

from .tempdir import TempDirectoryManager
from .vtt import find_timecode_splits


def natural_sort_key(s):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', s)]


def concatenate_transcripts(output_directory, output_prefix):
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

            # エンコーディングを検出
            with open(full_path, "rb") as f:
                raw_data = f.read()
                result = chardet.detect(raw_data)
                encoding = result['encoding']
                print(f"Detected encoding: {encoding} (confidence: {result['confidence']})")

            # 検出したエンコーディングでファイルを読み込む
            try:
                with open(full_path, "r", encoding=encoding) as infile:
                    outfile.write(infile.read())
                    outfile.write("\n\n")  # ファイル間に空行を追加
            except UnicodeDecodeError as e:
                print(f"Error decoding {fname} with {encoding}: {e}")
                print("Trying with 'utf-8' and error replacement...")
                with open(full_path, "r", encoding="utf-8", errors="replace") as infile:
                    outfile.write(infile.read())
                    outfile.write("\n\n")

    print(f"Exported concatenated transcript to {output_txt_file}")


def split_text_file(file_path):
    # エンコーディングを検出
    with open(file_path, "rb") as f:
        raw_data = f.read()
        result = chardet.detect(raw_data)
        encoding = result['encoding']
        print(f"Detected encoding for {os.path.basename(file_path)}: {encoding} (confidence: {result['confidence']})")

    try:
        with open(file_path, 'r', encoding=encoding) as file:
            lines = file.readlines()
    except UnicodeDecodeError as e:
        print(f"Error decoding {file_path} with {encoding}: {e}")
        print("Trying with 'utf-8' and error replacement...")
        with open(file_path, 'r', encoding='utf-8', errors='replace') as file:
            lines = file.readlines()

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
    for filename in os.listdir(directory):
        if filename.endswith(".txt") and not filename.endswith("_part_1.txt"):  # 既に分割されたファイルを除外
            file_path = os.path.join(directory, filename)
            parts = split_text_file(file_path)
            for index, part in enumerate(parts):
                part_filename = f"{os.path.splitext(filename)[0]}_part_{index + 1}.txt"
                part_path = os.path.join(directory, part_filename)
                with open(part_path, 'w', encoding='utf-8') as f:
                    f.writelines(part)
                print(f"File {filename} split into {part_filename}")


def aggregate_timestamps(text, segment_size=3):
    """
    複数の発言をセグメント化し、各セグメントの開始時にのみタイムスタンプを表示します。
    """
    # VTT形式のタイムスタンプと発言テキストのペアを抽出
    pattern = r'(\d{2}:\d{2}:\d{2}\.\d{3} --> \d{2}:\d{2}:\d{2}\.\d{3})\n(.*?)(?=\n\d{2}:\d{2}:\d{2}\.\d{3}|\Z)'
    pairs = re.findall(pattern, text, re.DOTALL)

    result = []
    for i, (timestamp, content) in enumerate(pairs):
        if i % segment_size == 0:
            # セグメントの先頭にタイムスタンプを追加
            start_time = re.match(r'(\d{2}:\d{2}:\d{2})\.\d{3}', timestamp).group(1)
            result.append(f"[{start_time}]")

        # コンテンツを追加（整形して）
        cleaned_content = content.strip()
        if cleaned_content:
            result.append(cleaned_content)

    return '\n'.join(result)


def concatenate_split_files(input_directory, new_prefix, prefix):
    """
    指定したディレクトリ内で、同じベース名を持ち、パート番号で分割されたファイルを探し、
    それらの内容を一つのファイルに結合します。結合されたファイルの名前は、
    元のファイル名に新しいプリフィクスを付けた形になります。
    """
    try:
        # ファイル名リストの取得
        all_files = [f for f in os.listdir(input_directory) if f.startswith(prefix) and not f.startswith(new_prefix)]

        # ファイルをグループ化
        file_groups = {}
        for filename in all_files:
            match = re.match(r'(.+)_part(\d+)\.txt', filename)
            if match:
                base_name, part_num = match.groups()
                if base_name not in file_groups:
                    file_groups[base_name] = []
                file_groups[base_name].append((int(part_num), filename))

        # 各グループを処理
        for base_name, files in file_groups.items():
            if len(files) > 1:  # 複数のパートがある場合のみ処理
                output_file_name = f"{new_prefix}{base_name}.txt"
                output_file_path = os.path.join(input_directory, output_file_name)

                with open(output_file_path, 'w', encoding='utf-8') as output_file:
                    for _, filename in sorted(files):
                        file_path = os.path.join(input_directory, filename)

                        # エンコーディングを検出
                        with open(file_path, "rb") as f:
                            raw_data = f.read()
                            result = chardet.detect(raw_data)
                            encoding = result['encoding']
                            print(f"Detected encoding for {filename}: {encoding} (confidence: {result['confidence']})")

                        try:
                            with open(file_path, 'r', encoding=encoding) as input_file:
                                output_file.write(f"### {filename}\n\n")
                                content = input_file.read()
                                # タイムスタンプを集約
                                aggregated_content = aggregate_timestamps(content)
                                output_file.write(aggregated_content + "\n\n")
                        except UnicodeDecodeError as e:
                            print(f"Error decoding {filename} with {encoding}: {e}")
                            print("Trying with 'utf-8' and error replacement...")
                            with open(file_path, 'r', encoding='utf-8', errors='replace') as input_file:
                                output_file.write(f"### {filename}\n\n")
                                content = input_file.read()
                                output_file.write(content + "\n\n")

                print(f"Files for {base_name} have been concatenated into: {output_file_path}")
            else:
                print(f"Skipping {base_name} as it doesn't have multiple parts.")

    except Exception as e:
        print(f"An error occurred: {e}")
