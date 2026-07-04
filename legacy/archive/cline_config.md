# 音声文字起こしシステム - Cline設定

## プロジェクト構造
音声文字起こしシステムは以下のモジュール構成で実装します：

### 1. メインモジュール (`audio_transcriber.py`)
- メイン関数と実行フロー制御
- コマンドラインインターフェース
- 各モジュールの統合
- 実行メニュー表示

### 2. 互換性モジュール (`compatibility.py`)
- Colab/ローカル環境の互換性関数
- 環境設定関連の機能
- APIキー管理（OpenAI, Anthropic）

### 3. 音声処理モジュール (`audio_processing.py`)
- 音声ファイルの変換・分割処理
- TempDirectoryManager クラス
- ファイル検出・処理機能
- 対応フォーマット処理

### 4. 文字起こしモジュール (`transcription.py`)
- AudioTranscriber クラス
- Whisper による文字起こし機能
- VTT形式出力処理

### 5. 後処理モジュール (`post_processing.py`)
- Claude による後処理機能
- タイムスタンプ処理
- ファイル結合・分割機能
- リトライメカニズム

### 6. ユーティリティモジュール (`utils.py`)
- エンコーディング検出関数
- ソート関数
- その他の共通ユーティリティ

### 7. 設定モジュール (`config.py`)
- 定数定義
- 設定値
- 特記事項

## 依存関係
- `audio_transcriber.py` → すべてのモジュール
- `audio_processing.py` → `utils.py`, `config.py`, `compatibility.py`
- `transcription.py` → `utils.py`, `config.py`, `compatibility.py`
- `post_processing.py` → `utils.py`, `config.py`, `compatibility.py`

## 実装ガイドライン
1. 各モジュールは単一責任原則に従って設計
2. 循環依存を避ける
3. 適切なエラーハンドリングを各モジュールに実装
4. 共通の定数や設定は `config.py` に集約
5. 各モジュールにはドキュメント文字列を適切に記述

## 将来の拡張計画
1. GUIインターフェース実装
2. 話者分離機能の追加
3. カスタムモデル対応
4. バッチ処理の強化
5. クラウド連携機能
