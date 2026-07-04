"""
ローカル環境の実行設定モジュール

入出力ディレクトリの解決と、環境変数／.envファイルからのAPIキー読み込みを担う。
（旧 colab_local_compatibility.py。Google Colab 対応は廃止し、ローカル実行に特化した）
"""

import os
import sys


def setup_environment():
    """
    ローカル実行環境の設定を行う。

    - 必要なパッケージが導入済みか確認する
    - カレントディレクトリ配下に Input / Output ディレクトリを用意する
    """
    print("ローカル環境で実行しています")

    # 必要なパッケージが既にインストールされていることを確認
    required_packages = ["openai", "anthropic", "pydub", "httpx", "moviepy"]
    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print(f"以下のパッケージをインストールする必要があります: {', '.join(missing_packages)}")
        print("pip install " + " ".join(missing_packages))
        print("インストール後に再度実行してください")
        sys.exit(1)

    # カレントディレクトリに Input / Output フォルダを用意する
    current_dir = os.getcwd()
    base_input_dir = os.path.join(current_dir, "Input")
    base_output_dir = os.path.join(current_dir, "Output")

    os.makedirs(base_input_dir, exist_ok=True)
    os.makedirs(base_output_dir, exist_ok=True)

    return {
        "base_input_dir": base_input_dir,
        "base_output_dir": base_output_dir,
    }


def get_api_keys():
    """
    APIキーを取得する。

    .envファイル（存在する場合）を読み込み、環境変数 OPENAI_API_KEY /
    ANTHROPIC_API_KEY の設定状況を確認する。
    """
    # .envファイルからの読み込みを試みる
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        print(".envファイルを使用するにはpython-dotenvをインストールしてください: pip install python-dotenv")

    # 環境変数の確認
    openai_api_key = os.getenv("OPENAI_API_KEY")
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")

    if not openai_api_key:
        print("警告: OPENAI_API_KEYが設定されていません。")
        print("環境変数として設定するか、.envファイルに追加してください。")
    else:
        print("OpenAI API keyが環境変数から読み込まれました。")

    if not anthropic_api_key:
        print("警告: ANTHROPIC_API_KEYが設定されていません。")
        print("環境変数として設定するか、.envファイルに追加してください。")
    else:
        print("Anthropic API keyが環境変数から読み込まれました。")
