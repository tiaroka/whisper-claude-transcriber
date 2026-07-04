"""実行時設定の遅延シングルトン。

get_settings() の初回呼び出しで Settings.load() を実行し、以降はキャッシュを返す。
これにより import 時の副作用（.env読込・APIキー確認・ディレクトリ生成）を排除する。
"""

from audio_transcript.settings import Settings

_settings = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.load()
    return _settings
