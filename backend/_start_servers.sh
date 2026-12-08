#!/bin/bash
# Start backend and frontend for local-only Fashion AI app.

# Kill any existing processes on the ports
fuser -k 8001/tcp 2>/dev/null
fuser -k 5174/tcp 2>/dev/null
sleep 1

cd /home/charancherry/fashion-ai-project/backend || exit 1
PYTHONPATH=/home/charancherry/fashion-ai-project/backend \
  nohup /home/charancherry/fashion-ai-project/venv/bin/uvicorn \
  app.main:app --host 127.0.0.1 --port 8001 --log-level warning \
  > /tmp/fashion-backend.log 2>&1 &
echo "backend pid=$!"

cd /home/charancherry/fashion-ai-project/frontend || exit 1
nohup npx vite --host 127.0.0.1 --port 5174 \
  > /tmp/fashion-frontend.log 2>&1 &
echo "frontend pid=$!"

sleep 2
echo "started"
