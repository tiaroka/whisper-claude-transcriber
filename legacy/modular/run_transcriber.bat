@echo off
echo ===================================
echo 音声文字起こしシステム - モジュール版
echo ===================================
echo.

REM Pythonが環境変数に設定されていることを確認
where python >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo Pythonが見つかりません。Pythonがインストールされ、環境変数に設定されていることを確認してください。
    pause
    exit /b
)

REM 必要なパッケージがインストールされているか確認
echo 必要なパッケージを確認しています...
python -c "import pydub, openai, anthropic, moviepy, tqdm, chardet, dotenv" >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo 必要なパッケージがインストールされていません。
    echo 以下のコマンドを実行してインストールしてください:
    echo pip install pydub openai anthropic moviepy tqdm chardet python-dotenv
    pause
    exit /b
)

REM 音声文字起こしシステムを実行
echo 音声文字起こしシステムを起動しています...
echo.
python audio_transcriber.py

pause
