#!/bin/bash
cd "$(dirname "$0")/web"
echo "德州扑克胜率助手已启动"
echo "浏览器打开: http://localhost:8080"
echo "按 Ctrl+C 停止"
python3 -m http.server 8080
