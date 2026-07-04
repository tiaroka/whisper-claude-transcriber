# tests/

## 現状

自動テスト（pytest 収集対象）はまだ整備されていない。Phase 4（モジュール分割）以降、
`vtt` 解析・`japanese` 重複除去など副作用のない純粋ロジックから単体テストを追加する予定。

## tests/manual/

ライブ API を実際に呼び出す**手動スモークスクリプト**を格納する。
課金・外部通信・環境依存（ハードコードされた入力パス等）を伴うため、
pytest の自動収集からは除外している（`pyproject.toml` の `addopts = "--ignore=tests/manual"`）。

| ファイル | 内容 |
|----------|------|
| `test_api_simple.py` | OpenAI Whisper API への接続確認 |
| `test_transcribe.py` | 指定音声ファイルの文字起こし確認（入力パスは要書き換え） |
| `test_basic.py` | 環境変数・ディレクトリの存在チェック |

実行例:

```bash
python tests/manual/test_basic.py
```
