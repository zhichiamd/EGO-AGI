@echo off
REM [编码] 本文件以 GBK/936 保存：cmd.exe 在 65001 代码页下解析含中文的批处理会丢字符，
REM        表现为 'xxx' is not recognized 之类的诡异报错；用编辑器修改后请仍以 ANSI/GBK 保存。
chcp 936 >nul 2>&1
REM 【关键】pip 读 requirements.txt 时按本机 locale(cp936) 解码，而该文件是 UTF-8，
REM        会导致 UnicodeDecodeError(gbk)；开启 Python UTF-8 模式让所有子进程统一按 UTF-8 读文件。
set "PYTHONUTF8=1"
echo ========================================
echo  EGO Agent Nuitka 打包脚本
echo ========================================
echo.

REM 检查 Python 3.12
py -3.12 --version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [错误] 未找到 Python 3.12，请先安装
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

REM 创建/校验虚拟环境（必须为 Python 3.12）
REM 注意：Nuitka 在 Python 3.13+ 上禁用 --mingw64，若 _build_venv 被其它 Python 版本污染会导致编译 FATAL 失败，
REM       故此处校验 venv 版本，非 3.12 时自动重建
echo [1/5] 校验虚拟环境...
set "VENV_VER="
if exist _build_venv\Scripts\python.exe (
    for /f "delims=" %%v in ('_build_venv\Scripts\python.exe -c "import sys;print(sys.version_info[0]*100+sys.version_info[1])" 2^>nul') do set "VENV_VER=%%v"
)
if not "%VENV_VER%"=="312" (
    echo [提示] 虚拟环境缺失或版本非 3.12（检测到: %VENV_VER%），重新创建...
    if exist _build_venv rmdir /s /q _build_venv
    py -3.12 -m venv _build_venv
    if %ERRORLEVEL% neq 0 (
        echo [错误] 创建虚拟环境失败
        pause
        exit /b 1
    )
    _build_venv\Scripts\python.exe -m ensurepip --upgrade >nul 2>&1
) else (
    echo 虚拟环境已就绪（Python 3.12）
)

REM 安装 Nuitka（构建期）与运行期依赖
REM 运行期依赖统一从 requirements.txt 读取，避免与本脚本双写漂移；
REM 此处只额外列构建/打包专用包（nuitka 编译器本体、构建期用于缓存的 ordered-set / zstandard）
echo [2/5] 安装 Nuitka 和依赖...
_build_venv\Scripts\python.exe -m pip install nuitka ordered-set zstandard -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo [错误] 安装构建依赖失败
    pause
    exit /b 1
)

REM 预配置 Nuitka 缓存：检查 MinGW64 编译器
echo [3/5] 配置编译器缓存...
set "NUITKA_CACHE_DIR=%USERPROFILE%\AppData\Local\Nuitka\Nuitka\Cache"
set "MINGW_CACHE=%NUITKA_CACHE_DIR%\downloads\gcc\x86_64\15.2.0posix-13.0.0-msvcrt-r6"
if not exist "%MINGW_CACHE%\mingw64\bin\gcc.exe" (
    echo [提示] MinGW64 未在缓存中找到，Nuitka 将自动下载
    echo 如果下载失败，请手动从以下地址下载并解压到 %MINGW_CACHE%
    echo https://github.com/brechtsanders/winlibs_mingw/releases/download/15.2.0posix-13.0.0-msvcrt-r6/winlibs-x86_64-posix-seh-gcc-15.2.0-mingw-w64msvcrt-13.0.0-r6.zip
) else (
    echo MinGW64 缓存已就绪
)

REM 清理旧的编译产物
echo [4/5] 清理旧产物...
if exist dist rmdir /s /q dist
if exist EGO_GUI.build rmdir /s /q EGO_GUI.build

REM 运行 Nuitka 编译
echo [5/5] 开始编译（预计 10-30 分钟）...
echo.
set NUITKA_CACHE_DIR=%NUITKA_CACHE_DIR%
_build_venv\Scripts\python.exe -m nuitka --assume-yes-for-downloads --onefile --standalone --windows-console-mode=disable --windows-icon-from-ico=EGO.ico --output-dir=dist --enable-plugin=tk-inter --include-package=agent --include-package=chromadb --include-package=dotenv --nofollow-import-to=tkinter.test --nofollow-import-to=test --mingw64 EGO_GUI.py

if %ERRORLEVEL% neq 0 (
    echo.
    echo [错误] 编译失败，请检查错误信息
    pause
    exit /b 1
)

echo.
echo ========================================
echo  编译完成！
echo ========================================
echo 输出位置: dist\EGO_GUI.exe
echo.
echo 使用方法:
echo 1. 将 dist\EGO_GUI.exe 复制到项目根目录（与 data/ 文件夹同级）
echo 2. 或将整个 data/ 文件夹复制到 EGO_GUI.exe 所在目录
echo 3. 运行时需要 LM Studio 服务在 localhost:1234 运行
echo 4. 首次运行会在同目录创建 data/logs/ 等运行时目录
echo 5. sys.json 和 data/prompts/ 为配置文件，可按需编辑
echo 6. untitled.env 需放在 EGO_GUI.exe 同目录（未提供则全部走 config.py 内置默认值）
echo 7. EGO.ico 为程序图标（由 EGO.png 转换），请保留用于重新打包
echo.
pause
