"""
CodeRAG - Interactive Code Retrieval System

An intelligent code search and analysis system that uses multiple retrieval strategies
with query refinement to find and understand code in repositories.
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import asyncio
import sys
import argparse
from pathlib import Path
from datetime import datetime
from loguru import logger

from coderag.orchestrators.main import MainOrchestrator
from coderag.models.query import UserQuery
from coderag.utils.beautiful_logger import configure_beautiful_logging, log_status, log_section

# Configure beautiful logging
configure_beautiful_logging(level="INFO")

async def interactive_mode_with_params(repo_path: str):
    """Run in interactive mode using Settings configuration."""
    from coderag.config.settings import Settings
    
    log_section("Interactive Mode")
    log_status("Type 'exit' or 'q' to quit", "info")
    log_status(f"Max iterations: {Settings.MAX_ITERATIONS}", "info")
    log_status(f"Mode: {'Code Completion' if Settings.CODE_COMPLETION else 'General QA'}", "info")
    
    # Create orchestrator with simplified interface
    orchestrator = MainOrchestrator(repo_path=repo_path)
    
    while True:
        try:
            query_text = input("\n💭 Enter your query: ").strip()
            
            if query_text.lower() in ['exit', 'quit', 'q']:
                logger.info("👋 Goodbye!")
                break
            
            if not query_text:
                continue
            
            user_query = UserQuery(query=query_text, timestamp=datetime.now())
            response = await orchestrator.process_query(user_query)
            
            print(f"\n📋 ANSWER:\n{response.answer}\n")
            print(f"Confidence: {response.confidence_score}/5 | Iterations: {response.total_iterations}")
            
        except KeyboardInterrupt:
            logger.info("\n👋 Goodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}")


def main():
    """Main entry point for CodeRAG - Interactive Mode."""
    parser = argparse.ArgumentParser(
        description="CodeRAG - Interactive Code Retrieval System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Interactive mode for querying code repositories.

Examples:
  # Analyze current directory
  python main.py
  
  # Analyze specific repository
  python main.py --repo /path/to/repo
  
  # Enable debug logging
  python main.py --debug
  
Note: All configuration (iterations, windows, etc.) is managed via setting.json
        """
    )
    
    parser.add_argument(
        "--repo",
        type=str,
        default=".",
        help="Repository path to analyze (default: current directory)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging"
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.debug:
        configure_beautiful_logging(level="DEBUG", debug=True)
    
    # Resolve repository path
    repo_path = Path(args.repo).resolve()
    if not repo_path.exists():
        log_status(f"Repository path does not exist: {repo_path}", "error")
        sys.exit(1)
    
    log_section("CodeRAG Interactive System")
    log_status(f"Repository: {repo_path}", "info")
    
    # Run interactive mode - databases will be initialized automatically by orchestrator
    async def run_interactive():
        await interactive_mode_with_params(str(repo_path))
    
    asyncio.run(run_interactive())


if __name__ == "__main__":
    main()
