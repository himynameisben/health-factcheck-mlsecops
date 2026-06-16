#!/usr/bin/env bash
# 啟動 demo 網站，detached（用 setsid，ssh 結束後仍存活）。
#
# 用法（在有 GPU 的機器上）：
#   bash webapp/run.sh          # 預設 port 8000
#   PORT=8080 bash webapp/run.sh
#
# 停止：pkill -f "app-dir webapp"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UV="${UV:-$HOME/.local/bin/uv}"
PORT="${PORT:-8000}"

cd "$REPO_ROOT"

# 只殺自己的 server（用 webapp 唯一識別；勿用寬鬆的 "uvicorn app:app"，
# 那會誤殺 box 上其他人的 uvicorn 服務）。
pkill -f "app-dir webapp" 2>/dev/null || true
sleep 2

setsid nohup "$UV" run --no-sync uvicorn app:app \
  --app-dir webapp --host 0.0.0.0 --port "$PORT" \
  > /tmp/webapp.log 2>&1 < /dev/null &

echo "launched detached on :$PORT (log: /tmp/webapp.log)"
echo "停止：pkill -f \"app-dir webapp\""
