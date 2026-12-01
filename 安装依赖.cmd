@echo off
echo 安装后端 Python 依赖（清华源）...
pip install -r "%~dp0requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
echo 完成。
pause
