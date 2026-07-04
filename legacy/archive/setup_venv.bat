@echo off
echo ===== Python仮想環境のセットアップを開始します =====

REM 仮想環境のディレクトリ
set VENV_DIR=venv

REM 仮想環境が既に存在するか確認
if exist %VENV_DIR% (
    echo 仮想環境が既に存在します。
    choice /C YN /M "再作成しますか？ (Y/N)"
    if errorlevel 2 goto :ACTIVATE_VENV
    echo 既存の仮想環境を削除します...
    rmdir /S /Q %VENV_DIR%
)

echo 新しい仮想環境を作成しています...
python -m venv %VENV_DIR%

:ACTIVATE_VENV
echo 仮想環境をアクティブ化しています...
call %VENV_DIR%\Scripts\activate.bat

echo 必要なパッケージをインストールしています...
pip install --upgrade pip
pip install openai==1.54.0 anthropic pydub moviepy tqdm python-dotenv

echo.
echo ===== セットアップが完了しました =====
echo.
echo 仮想環境を使用するには:
echo   1. コマンドプロンプトで 'venv\Scripts\activate.bat' を実行
echo   2. 'python audio_transcriber.py' でプログラムを実行
echo.
echo APIキーを設定するには:
echo   1. '.env' ファイルを作成し、以下の内容を追加:
echo      OPENAI_API_KEY=your_openai_api_key
echo      ANTHROPIC_API_KEY=your_anthropic_api_key
echo.
echo 終了するには何かキーを押してください...
pause > nul
