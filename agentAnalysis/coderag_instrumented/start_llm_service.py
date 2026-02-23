#!/usr/bin/env python3
"""
LLM Service Startup Script.

Starts the LLM microservice that handles all LLM calls from the CodeRAG agent.

Note: This script requires the fast_service framework. 
If you get a ModuleNotFoundError, activate the virtual environment:
    source agentAnalysis/bin/activate
"""

import os
import sys
from pathlib import Path

# Disable HuggingFace network checks before any imports
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Add agentAnalysis lib to path for fast_service
venv_lib = project_root / "agentAnalysis" / "lib"
if venv_lib.exists():
    import site
    site.addsitedir(str(venv_lib))

from agentAnalysis.coderag_instrumented.llm_service import fast_service_manager
from fast_service import FastServiceConfig

if __name__ == "__main__":
    config_path = project_root / "agentAnalysis" / "coderag_instrumented" / "config" / "llm-service.yml"
    
    if not config_path.exists():
        print(f"❌ Configuration file not found: {config_path}")
        sys.exit(1)
    
    config = FastServiceConfig.load_from_file(str(config_path))
    
    print("=" * 80)
    print("🚀 Starting LLM Service on port 8100...")
    print("=" * 80)
    print(f"📊 Monitoring enabled: Saving to {config.monitor_storage.store_dir}")
    print(f"📁 Intermediate results: Saving to {config.intermediate_storage.store_dir}")
    print()
    print("Services available:")
    print("  • query_analyzer_llm")
    print("  • cypher_generator_llm")
    print("  • sufficiency_evaluator_llm")
    print("  • query_refinement_llm")
    print("  • response_generator_llm")
    print()
    print("Press Ctrl+C to stop the service")
    print("=" * 80)
    print()
    
    fast_service_manager.execute(config)
