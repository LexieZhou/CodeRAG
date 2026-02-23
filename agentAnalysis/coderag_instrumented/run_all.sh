#!/bin/bash
set -e

echo "🚀 Starting CodeRAG with Full Monitoring..."
echo ""

# Get project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

# Use virtual environment's Python explicitly
VENV_PYTHON="$PROJECT_ROOT/agentAnalysis/bin/python"

if [ ! -f "$VENV_PYTHON" ]; then
    echo "❌ Virtual environment Python not found at: $VENV_PYTHON"
    exit 1
fi

echo "🔧 Using virtual environment Python: $VENV_PYTHON"

# Create results directories
mkdir -p agentAnalysis/results/monitor_data
mkdir -p agentAnalysis/results/intermediate_data

# Clean Python cache files
echo "🧹 Cleaning cache and old data..."
find . -type d -name "__pycache__" -not -path "./agentAnalysis/lib/*" -not -path "./.venv/*" -exec rm -rf {} + 2>/dev/null || true
find . -type f -name "*.pyc" -not -path "./agentAnalysis/lib/*" -not -path "./.venv/*" -delete 2>/dev/null || true
find . -type f -name "*.pyo" -not -path "./agentAnalysis/lib/*" -not -path "./.venv/*" -delete 2>/dev/null || true

# Clear old monitoring data
rm -f agentAnalysis/results/monitor_data/*.csv
rm -rf agentAnalysis/results/intermediate_data/requests/*
echo "   ✅ Cache and old data cleared"

# Start LLM Service
echo "📡 Starting LLM Service on port 8100..."
"$VENV_PYTHON" agentAnalysis/coderag_instrumented/start_llm_service.py > agentAnalysis/results/llm_service.log 2>&1 &
LLM_PID=$!
echo "   📋 Logs: agentAnalysis/results/llm_service.log"

# Cleanup function
cleanup() {
    echo ""
    echo "🛑 Shutting down LLM service (PID: $LLM_PID)..."
    kill $LLM_PID 2>/dev/null || true
    sleep 1
    kill -9 $LLM_PID 2>/dev/null || true
    echo "✅ Cleanup complete"
}

trap cleanup EXIT INT TERM

# Wait for service to start
echo "⏳ Waiting for LLM service to start..."
MAX_WAIT=30
WAITED=0
while [ $WAITED -lt $MAX_WAIT ]; do
    if curl -s http://127.0.0.1:8100/docs > /dev/null 2>&1; then
        break
    fi
    sleep 2
    WAITED=$((WAITED + 2))
    echo "   Waiting... ($WAITED seconds)"
done

# Final check
if ! curl -s http://127.0.0.1:8100/docs > /dev/null 2>&1; then
    echo "❌ Failed to start LLM service after ${MAX_WAIT} seconds"
    echo "📋 Check logs: agentAnalysis/results/llm_service.log"
    exit 1
fi

echo "✅ LLM Service started successfully"
echo "📊 API docs: http://127.0.0.1:8100/docs"
echo ""
echo "🎯 Starting main CodeRAG program..."
echo ""

# Start main program
# If first arg doesn't start with --, assume it's the repo path and add --repo
if [ $# -gt 0 ] && [[ ! "$1" =~ ^-- ]]; then
    "$VENV_PYTHON" main.py --repo "$@"
else
    "$VENV_PYTHON" main.py "$@"
fi
