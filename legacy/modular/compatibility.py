#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
互換性モジュール

このモジュールはGoogle ColabとローカルPC環境の互換性を管理します。
環境設定、APIキーの取得、パスの設定など、環境に依存する機能を提供します。
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

def is_running_in_colab():
    """
    現在の実行環境がGoogle Colabかどうかを判定します。
    
    Returns:
        bool: Google Colab環境の場合はTrue、それ以外はFalse
    """
    try:
        import google.colab
        return True
    except ImportError:
        return False

def setup_environment():
    """
    実行環境に応じて必要な設定を行います。
    
    Returns:
        dict: 環境設定情報を含む辞書
    """
    # 環境変数の読み込み
    load_dotenv()
    
    if is_running_in_colab():
        # Google Colab環境の場合
        from google.colab import drive
        
        # Google Driveをマウント
        drive.mount('/content/drive')
        
        # 作業ディレクトリの設定
        work_dir = '/content/drive/MyDrive/audio_transcript'
        os.makedirs(work_dir, exist_ok=True)
        
        # 入出力ディレクトリの設定
        base_input_dir = os.path.join(work_dir, 'input')
        base_output_dir = os.path.join(work_dir, 'output')
    else:
        # ローカル環境の場合
        # スクリプトのディレクトリを取得
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 入出力ディレクトリの設定
        base_input_dir = os.path.join(script_dir, 'input')
        base_output_dir = os.path.join(script_dir, 'output')
    
    # 入出力ディレクトリの作成
    os.makedirs(base_input_dir, exist_ok=True)
    os.makedirs(base_output_dir, exist_ok=True)
    
    print(f"入力ディレクトリ: {base_input_dir}")
    print(f"出力ディレクトリ: {base_output_dir}")
    
    return {
        "base_input_dir": base_input_dir,
        "base_output_dir": base_output_dir
    }

def get_api_keys():
    """
    APIキーを環境に応じた方法で取得し、環境変数に設定します。
    
    Returns:
        dict: APIキー情報を含む辞書
    """
    api_keys = {}
    
    if is_running_in_colab():
        # Google Colab環境の場合はSecret Managerから取得
        try:
            from google.cloud import secretmanager
            
            # Secret Managerクライアントの初期化
            client = secretmanager.SecretManagerServiceClient()
            
            # プロジェクトIDの設定
            project_id = os.getenv("GCP_PROJECT_ID")
            if not project_id:
                print("GCP_PROJECT_ID環境変数が設定されていません。")
                print("環境変数またはSecret Managerからの取得をスキップします。")
                return api_keys
            
            # OpenAI APIキーの取得
            openai_secret_name = f"projects/{project_id}/secrets/OPENAI_API_KEY/versions/latest"
            openai_response = client.access_secret_version(name=openai_secret_name)
            os.environ["OPENAI_API_KEY"] = openai_response.payload.data.decode("UTF-8")
            api_keys["openai"] = os.environ["OPENAI_API_KEY"]
            
            # Anthropic APIキーの取得
            anthropic_secret_name = f"projects/{project_id}/secrets/ANTHROPIC_API_KEY/versions/latest"
            anthropic_response = client.access_secret_version(name=anthropic_secret_name)
            os.environ["ANTHROPIC_API_KEY"] = anthropic_response.payload.data.decode("UTF-8")
            api_keys["anthropic"] = os.environ["ANTHROPIC_API_KEY"]
            
            print("APIキーをSecret Managerから取得しました。")
            
        except Exception as e:
            print(f"Secret Managerからの取得に失敗しました: {str(e)}")
            print("環境変数から取得を試みます。")
    
    # 環境変数からAPIキーを取得（Colab環境でSecret Managerが失敗した場合や、ローカル環境の場合）
    if "OPENAI_API_KEY" not in os.environ:
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key
            api_keys["openai"] = openai_api_key
        else:
            print("OPENAI_API_KEY環境変数が設定されていません。")
    else:
        api_keys["openai"] = os.environ["OPENAI_API_KEY"]
    
    if "ANTHROPIC_API_KEY" not in os.environ:
        anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        if anthropic_api_key:
            os.environ["ANTHROPIC_API_KEY"] = anthropic_api_key
            api_keys["anthropic"] = anthropic_api_key
        else:
            print("ANTHROPIC_API_KEY環境変数が設定されていません。")
    else:
        api_keys["anthropic"] = os.environ["ANTHROPIC_API_KEY"]
    
    # APIキーの検証
    if "openai" in api_keys:
        print("OpenAI APIキーが設定されています。")
    else:
        print("警告: OpenAI APIキーが設定されていません。Whisperによる文字起こしが機能しません。")
    
    if "anthropic" in api_keys:
        print("Anthropic APIキーが設定されています。")
    else:
        print("警告: Anthropic APIキーが設定されていません。Claudeによる後処理が機能しません。")
    
    return api_keys

def install_required_packages():
    """
    必要なパッケージをインストールします。
    Google Colab環境の場合のみ実行されます。
    """
    if is_running_in_colab():
        import subprocess
        print("必要なパッケージをインストールしています...")
        
        # 必要なPythonパッケージのインストール
        subprocess.run([
            "pip", "install", 
            "google-cloud-secret-manager", 
            "openai", 
            "anthropic", 
            "pydub", 
            "httpx==0.26.0", 
            "openai==1.54.0",
            "python-dotenv",
            "tqdm",
            "moviepy",
            "chardet"
        ], check=True)
        
        # FFmpegのインストール
        subprocess.run(["apt-get", "install", "-y", "ffmpeg"], check=True)
        
        print("パッケージのインストールが完了しました。")
