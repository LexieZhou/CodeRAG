#!/bin/bash

echo "🔬 CodeRAG Agent Analysis"
echo "=========================="
echo ""

# Get project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

# Use virtual environment's Python
VENV_PYTHON="$PROJECT_ROOT/agentAnalysis/bin/python"

if [ ! -f "$VENV_PYTHON" ]; then
    echo "❌ Virtual environment Python not found at: $VENV_PYTHON"
    exit 1
fi

# Check if results exist
RESULTS_DIR="$PROJECT_ROOT/agentAnalysis/results/monitor_data"
if [ ! -d "$RESULTS_DIR" ]; then
    echo "❌ No results directory found. Please run CodeRAG first."
    echo "   Use: ./agentAnalysis/coderag_instrumented/run_all.sh --repo <path>"
    exit 1
fi

# Run complete analysis (client + server)
echo "📊 Running complete analysis..."
"$VENV_PYTHON" agentAnalysis/coderag_instrumented/analysis/analyze_full.py

echo ""
echo "=========================="
echo "💡 To view intermediate data (requests/responses), run:"
echo "   $VENV_PYTHON agentAnalysis/coderag_instrumented/analysis/view_intermediate.py"
echo ""
