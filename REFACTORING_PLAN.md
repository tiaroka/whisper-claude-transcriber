# 音声文字起こしシステム リファクタリング計画書

> 生成日時: 2026-07-04
> 対象: `audio-transcript`（音声・動画 → 高精度文字起こし CLI）
> ステータス: **設計フェーズ（Phase 4 相当・文書化のみ）**。実装は本計画の承認後に着手する。

---

## 0. 前提となる意思決定（確定事項）

| 項目 | 決定 |
|------|------|
| 最終ゴール | 全面パッケージ化（`src/` レイアウト、Phase 0〜5） |
| 今回の範囲 | **本計画書の作成まで**。コード改変はまだ行わない |
| 旧世代の扱い | `legacy/` へ退避する（**削除しない**、安全網として保持） |
| Colab 対応 | **廃止し、ローカル専用化する** |
| ディレクトリ | 現状のフラット構成から `src/` パッケージ構成へ再編する |

---

## 1. 現状分析サマリ

### 1.1 コードベースの実態

- 実質の本体は `audio_transcriber_202506.py` — **1,558行の単一ファイル**。
- 同一アプリの **4世代が同居**: `202502.py` / `parallel.py` / `202506.py` / `modular/`、加えて `archive/*.ipynb`。
- 補助モジュール: `config.py`, `japanese_text_processor.py`, `colab_local_compatibility.py`。
- **依存管理ファイルが存在しない**（`requirements.txt` / `pyproject.toml` なし）。
- テストがルート直下に散乱（`test_api_simple.py`, `test_basic.py`, `test_transcribe.py`, `test_output.txt`）。

### 1.2 一言でいえば

「同じアプリの4世代が1フォルダに同居し、最新版が1,500行のモノリスになっている」状態。
設計思想そのものより、**世代交代の未整理**と**責務の一枚岩化**が最大の技術的負債。

---

## 2. 問題点一覧（優先度付き）

### 🔴 Critical

**C-1. 設定ファイルが一部無視されている（実バグ）**
`transcriber_config.json` に `"claude_model": "claude-opus-4-20250514"` があるが、コードは
`audio_transcriber_202506.py:641` と `:1132` で**モデル名をハードコード**しており、設定値が反映されない。
- 加えて当該モデル（Opus 4 / 2025-05）は現行では旧世代。設定経由に直したうえで最新モデルへ更新できるようにする。
- Whisper も `whisper-1` 固定（`:465`）。

**C-2. 4世代のコード重複**
`natural_sort_key`, `is_audio_file`, `is_video_file`, `is_encoded_audio_file`, `concatenate_transcripts`,
`concatenate_split_files`, `aggregate_timestamps`, `find_timecode_splits`, `split_text_file`,
`split_text_files_by_timecode` など **11関数以上**が複数世代に重複コピーされている。
→ バグ修正が全世代へ伝播せず、片方だけ直る温床。

**C-3. `modular/` が git 未追跡の放棄されたリファクタ試行**
`git ls-files modular/` が空 = 未追跡。中に `venv/`（数百MB）や処理済み音声・出力 txt を巻き込んでいる。
過去に一度モジュール分割を試みて頓挫した痕跡であり、今回はこれを正しくやり直す。

### 🟠 High（保守性・テスト容易性）

**H-1. 単一ファイルに全責務が同居**
`202506.py` に、設定グローバル / 進捗管理 / 一時ディレクトリ管理 / 音声変換(mp worker) / 音声分割 /
Whisper 文字起こし(class) / VTT 解析 / Claude 後処理(batch) / 重複除去 / タイムスタンプ集約 /
結合 / CLI メニュー がすべて詰まっている。→ 単体テスト不能、変更の影響範囲が読めない。

**H-2. import 時に副作用が走る（グローバル初期化）**
`audio_transcriber_202506.py:132-144` で、モジュール読み込み時点で `setup_environment()`・
`get_api_keys()`・`get_config()` が実行され、`MAX_WORKERS` 等がグローバル定数化。
→ import しただけで API キーを要求し、テストも設定差し替えも困難。設定変更に「再起動が必要」なのも同根。

**H-3. Colab 用の pip/apt を実行時に subprocess で走らせる**
`audio_transcriber_202506.py:73-77` および `colab_local_compatibility.py:31-33`。
本番コードに環境構築処理が混入。→ **ローカル専用化で全面削除対象**。

**H-4. API キー取得・検証の重複**
`os.getenv("ANTHROPIC_API_KEY")` + `ValueError` の同一パターンが全世代に散在。
クライアント生成が一元化されていない。

### 🟡 Medium

- **M-1.** `_timestamp_to_seconds` が同一ファイル内でメソッド版（`:548`）と関数版（`:914`）に二重定義。
- **M-2.** 例外処理が `print` + `sys.exit` 中心で、ライブラリとして再利用不可。
- **M-3.** テストが体系化されておらず、CI もない。

---

## 3. 目標アーキテクチャ

### 3.1 ディレクトリ構成（再編後）

```
audio-transcript/
├── pyproject.toml              ★新規: 依存・エントリポイント・ツール設定を集約
├── README.md                   ローカル専用に書き換え
├── .env                        （現状維持・gitignore済）
├── transcriber_config.json     設定ファイル（スキーマは Settings と対応）
│
├── src/audio_transcript/
│   ├── __init__.py
│   ├── settings.py             Settings(dataclass/pydantic)。グローバル排除・明示注入
│   ├── env.py                  ローカル用パス解決・API キー読込（旧 compat のローカル分岐のみ）
│   ├── clients.py              OpenAI / Anthropic クライアント生成を一元化
│   ├── progress.py             ProgressManager
│   ├── audio/
│   │   ├── temp.py             TempDirectoryManager
│   │   └── convert.py          変換・分割（multiprocessing worker）
│   ├── transcribe/
│   │   ├── whisper.py          Whisper 呼び出し
│   │   └── vtt.py              VTT 解析・タイムスタンプ補正
│   ├── postprocess/
│   │   ├── japanese.py         旧 japanese_text_processor（ほぼ現状維持）
│   │   └── claude.py           Claude バッチ処理。モデルは Settings 参照
│   ├── pipeline.py             各段を組む処理フロー（menu 1〜5 相当）
│   └── cli.py                  メニュー表示・引数解釈のみ（薄く保つ）
│
├── tests/                      test_* を集約
│   ├── test_vtt.py
│   ├── test_japanese.py
│   └── ...
│
└── legacy/                     ★旧世代の退避先（削除しない）
    ├── audio_transcriber_202502.py
    ├── audio_transcriber_parallel.py
    ├── modular/                （venv を除外して退避、または丸ごと）
    ├── colab_local_compatibility.py
    ├── colab-notebook.ipynb / colab_local_compatibility.py 系
    └── archive/               （既存 ipynb 群）
```

### 3.2 設計原則

- **設定は注入する**: import 副作用を排し、`Settings` を明示的に渡す。グローバル定数 `MAX_WORKERS` 等を廃止。
- **I/O とロジックの分離**: API 呼び出し（`clients`）とドメインロジック（`postprocess`, `vtt`）を分ける。
- **CLI は薄く**: `cli.py` はメニューと `pipeline` 呼び出しのみ。ロジックを持たせない。
- **モデル名は設定から**: ハードコードを撤廃し `Settings.claude_model` を単一の真実の源とする。
- **ローカル専用**: `is_running_in_colab()` 分岐、Secret Manager、drive.mount、実行時 pip/apt を全撤去。

---

## 4. 実施フェーズ（段階的・各段でテスト可能に）

| Phase | 内容 | 主な対象 | リスク |
|-------|------|----------|--------|
| **0. 整地** | `legacy/` を作成し旧世代（202502 / parallel / modular / archive / compat）を退避。`pyproject.toml`・`requirements.txt` を新規作成。テスト実行環境を確立 | ファイル移動・新規 | 低 |
| **1. ローカル専用化** | `colab_local_compatibility.py` の Colab 分岐と `202506.py:73-77` の実行時 pip/apt を撤去。`env.py` に再編 | H-3 | 低〜中 |
| **2. 設定の脱グローバル化** | import 副作用を排除し `Settings` を明示注入。**C-1（モデルハードコード）を設定参照に修正** | H-2, C-1 | 中（初期化順序） |
| **3. クライアント/キー一元化** | `clients.py` に集約、重複 getenv/ValueError を撤去 | H-4 | 低 |
| **4. モジュール分割** | 1,558行を責務ごとに機械的に切り出し。**ロジックは変えず移動のみ**。M-1 の二重定義も解消 | H-1, M-1 | 中（import 経路） |
| **5. CLI を薄く・旧版正式削除** | `cli.py` を薄く保ち、共通ヘルパを一本化（C-2）。旧世代の削除可否を最終判断 | C-2, M-2 | 中 |

各 Phase 完了後、**メニュー 1〜5 の主要フローが通ること**を確認してから次へ進む。
1 修正で 2 ファイル以上の構造変更が必要になった場合は一旦停止し、アプローチを再報告する。

---

## 5. ローカル専用化で削除・変更される箇所（具体）

| ファイル:行 | 内容 | 対応 |
|-------------|------|------|
| `audio_transcriber_202506.py:73-77` | Colab 時の実行時 pip install / apt-get ffmpeg | 削除 |
| `colab_local_compatibility.py:8-16` | `is_running_in_colab()` | 削除 |
| `colab_local_compatibility.py:22-37` | Colab 分岐（drive.mount / pip / apt / Drive パス） | 削除 |
| `colab_local_compatibility.py:79-120` | Secret Manager による API キー取得 | 削除 |
| `colab_local_compatibility.py:38-71, 121-145` | ローカル分岐（パス解決・.env 読込） | `env.py` として存続 |
| `README.md` の Colab 節（L83-106, L145-149 等） | Colab 手順 | ローカル専用に書き換え |

---

## 6. 未確認・要検討事項

- `legacy/modular/` を退避する際、内包する `venv/`・処理済み音声/出力は退避対象から除外するか（サイズ大）。
- `.gitignore` に `legacy/`・`venv/`・`Input/`・`Output/` が適切に含まれているか要確認。
- Claude モデルを設定経由に直した後、既定値を現行世代（例: Opus 4.8）へ更新するかは別途判断。
- テストの内容（API モック有無）と CI 導入の是非は Phase 0 で方針決定する。

---

## 7. 次のアクション

本計画書のレビュー後、**Phase 0（整地）から着手**する。
グローバル設定の方針に従い、各 Phase 着手前に影響ファイル一覧・アプローチ・リスクを再提示し、
承認（「進めて」）を得てから実装する。
