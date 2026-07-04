# 音声文字起こしシステム

音声・動画ファイルから高品質な文字起こしを生成するシステムです。OpenAIのWhisperモデルとAnthropicのClaudeモデルを組み合わせて使用し、正確で読みやすい文字起こしを実現します。

## 機能

- 様々な音声・動画フォーマットに対応（MP3, WAV, MP4, AVI, MOV, M4A, AAC）
- 長時間の音声ファイルを自動分割
- OpenAI Whisperによる高精度な音声認識
- Claude AIによる文字起こし結果の整形・修正
- タイムスタンプの自動生成と集約
- 日本語特化の重複検出・テキスト統合機能（最新版）
- 並列処理による高速化（設定可能なワーカー数）

## システム要件

- Python 3.8以上
- FFmpeg（音声・動画ファイルの処理に必要）
- OpenAI API キー（Whisper文字起こし用）
- Anthropic API キー（Claude後処理用）

## インストール方法

1. リポジトリをクローンまたはダウンロードします。

2. 必要なパッケージをインストールします。

```bash
pip install pydub openai anthropic moviepy tqdm chardet python-dotenv
```

3. FFmpegをインストールします。

- Windows: `choco install ffmpeg`
- Mac: `brew install ffmpeg`
- Linux: `apt-get install ffmpeg`

4. APIキーを設定します。

`.env`ファイルをプロジェクトのルートディレクトリに作成し、以下の内容を記述します。

```
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

または環境変数として設定することもできます。

## 使用方法

ローカル環境（Windows / Mac / Linux）で実行します。

1. 入力ディレクトリに処理したい音声・動画ファイルを配置します。
   - デフォルトでは `Input` ディレクトリが使用されます。

2. プログラムを実行します。
   ```bash
   python audio_transcriber_202506.py
   ```
   旧版（`audio_transcriber_202502.py` / `audio_transcriber_parallel.py`）は
   `legacy/` に退避しています。通常は最新版を使用してください。

3. メニューから実行したい処理を選択します。
   - **1**: 音声ファイルのエンコードと分割
   - **2**: 音声からテキストへの変換
   - **3**: 最適化フロー: Whisper → 日本語処理 → Claude（推奨）※最新版のみ
   - **4**: 日本語特化処理による高精度統合 ※最新版のみ
   - **5**: 全ての処理を順番に実行（推奨）
   - **6**: 並列処理設定の確認・変更 ※最新版のみ
   - **7**: 全般設定変更 ※最新版のみ
   - **0**: 終了

5. 処理が完了すると、結果が `Output` ディレクトリに保存されます。

### バージョンの違い

本プロジェクトには複数のバージョンの文字起こしスクリプトが含まれています：

1. **audio_transcriber_202506.py（最新版・推奨）**:
   - 標準版と並列版を統合し、ワーカー数を設定可能に
   - 日本語特化の重複検出・テキスト統合機能を実装
   - 最適化フロー: Whisper → 日本語処理 → Claude の新しい処理パイプライン
   - 設定ファイル（transcriber_config.json）による柔軟な設定が可能

2. **audio_transcriber_202502.py（旧標準版）**:
   - 単一スレッドで処理を行います
   - メモリ使用量が少なく、リソースの制約がある環境に適しています
   - 処理速度よりも安定性を重視する場合に適しています

3. **audio_transcriber_parallel.py（旧並列版）**:
   - ThreadPoolExecutorを使用した並列処理を実装しています
   - 複数のファイルを同時に処理することで、処理速度が向上します
   - ワーカー数を指定して、CPU使用率を調整できます

特別な理由がない限り、最新版（audio_transcriber_202506.py）の使用を推奨します。

## モジュール構成

処理は `audio_transcript/` パッケージに責務ごとに分割されています。ルートの
`audio_transcriber_202506.py` は起動用の薄いシムです。

```
audio_transcriber_202506.py   起動エントリ（audio_transcript.cli:main を呼ぶだけ）
audio_transcript/
├── cli.py            対話メニュー
├── flows.py          音声変換・文字起こしの実行フロー
├── settings.py       実行時設定（パス・ワーカー数・設定）
├── runtime.py        設定の遅延シングルトン（get_settings）
├── env.py            入出力パス解決・APIキー読み込み
├── config.py         設定管理（transcriber_config.json の読み書き）
├── clients.py        OpenAI / Anthropic クライアント生成の一元化
├── progress.py       並列処理の進捗管理
├── tempdir.py        一時ディレクトリ（tmp_whisper_*）管理
├── audio_files.py    音声・動画ファイルの判定
├── audio.py          音声のエンコード・分割（並列）
├── whisper.py        Whisper による並列文字起こし
├── vtt.py            VTT 解析・タイムスタンプ変換
├── tokens.py         トークン数推定・バッチサイズ計算
├── claude.py         Claude によるバッチ整形
├── japanese.py       日本語特化の重複検出・テキスト統合
└── japanese_flow.py  最適化フロー（Whisper→日本語処理→Claude）と統合
```

設定は `transcriber_config.json`（処理パラメータ・ワーカー数・言語・Claudeモデル等）で管理します。

## 処理フロー

### 従来のフロー（旧版）
1. **音源変換**: 様々な形式の音声・動画ファイルをMP3形式に変換
2. **音声分割**: 長い音声ファイルを処理しやすい長さに分割（デフォルト25分）
3. **文字起こし**: OpenAI Whisperを使用して音声をテキストに変換
4. **後処理**: Claude AIを使用して文字起こし結果を整形・修正
5. **結合**: 分割されたファイルを再結合して最終出力を生成

### 最適化フロー（最新版・推奨）
1. **音源変換**: 様々な形式の音声・動画ファイルをMP3形式に変換
2. **音声分割**: 長い音声ファイルを処理しやすい長さに分割（設定可能、デフォルト20分）
3. **文字起こし**: OpenAI Whisperを使用して音声をテキストに変換（VTT形式）
4. **日本語最適化処理**: 重複検出・除去、テキストマージ
5. **Claude処理**: バッチ処理による効率的な整形・修正
6. **最終出力**: 高品質な文字起こしファイルを生成

## 注意事項

- APIキーは安全に管理してください。
- 処理時間は音声の長さや品質によって異なります。
- 大きなファイルの処理にはメモリが必要です。
- APIの使用には料金が発生する場合があります。

## ライセンス

このプロジェクトはMITライセンスの下で公開されています。
