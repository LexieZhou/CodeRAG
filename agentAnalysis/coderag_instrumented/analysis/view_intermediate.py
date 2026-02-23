#!/usr/bin/env python3
"""
View intermediate request/response data from CodeRAG agent execution.
"""
import json
from pathlib import Path
from datetime import datetime
import sys

def list_intermediate_files(intermediate_dir: Path):
    """List all intermediate data files."""
    print("\n" + "="*80)
    print("📂 INTERMEDIATE DATA FILES")
    print("="*80)
    
    requests_dir = intermediate_dir / "requests"
    
    if not requests_dir.exists():
        print("⚠️  No intermediate data directory found.")
        return []
    
    json_files = sorted(requests_dir.glob("*.json"))
    
    if not json_files:
        print("⚠️  No intermediate data files found.")
        return []
    
    print(f"\n📊 Found {len(json_files)} intermediate data files:\n")
    
    for i, file_path in enumerate(json_files, 1):
        file_size = file_path.stat().st_size
        mod_time = datetime.fromtimestamp(file_path.stat().st_mtime)
        print(f"  {i}. {file_path.name}")
        print(f"     Size: {file_size:,} bytes | Modified: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    return json_files

def view_file(file_path: Path):
    """View the contents of an intermediate data file."""
    print("\n" + "="*80)
    print(f"📄 FILE: {file_path.name}")
    print("="*80)
    
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        # Pretty print the JSON
        print(json.dumps(data, indent=2, ensure_ascii=False))
        
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing JSON: {e}")
    except Exception as e:
        print(f"❌ Error reading file: {e}")

def analyze_llm_calls(intermediate_dir: Path):
    """Analyze LLM calls from intermediate data."""
    print("\n" + "="*80)
    print("🤖 LLM CALL ANALYSIS")
    print("="*80)
    
    requests_dir = intermediate_dir / "requests"
    
    if not requests_dir.exists():
        print("⚠️  No requests directory found.")
        return
    
    json_files = list(requests_dir.glob("*.json"))
    
    if not json_files:
        print("⚠️  No intermediate data found.")
        return
    
    llm_services = [
        "response_generator_llm",
        "sufficiency_evaluator_llm",
        "query_refinement_llm",
        "cypher_generator_llm",
        "query_analyzer_llm"
    ]
    
    llm_calls = {service: [] for service in llm_services}
    
    for file_path in json_files:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            func_name = data.get('func_name', '')
            if func_name in llm_services:
                llm_calls[func_name].append(data)
        except Exception as e:
            print(f"⚠️  Error reading {file_path.name}: {e}")
    
    # Print summary
    print(f"\n📊 LLM Call Summary:\n")
    total_calls = sum(len(calls) for calls in llm_calls.values())
    print(f"  Total LLM calls: {total_calls}")
    
    for service, calls in llm_calls.items():
        if calls:
            print(f"\n  🤖 {service}: {len(calls)} calls")
            for i, call in enumerate(calls, 1):
                req = call.get('request', {})
                # Show a preview of the input
                if 'user_query' in req:
                    query = req['user_query'][:100] + '...' if len(req.get('user_query', '')) > 100 else req.get('user_query', '')
                    print(f"     {i}. Query: {query}")
                elif 'prompt' in req:
                    prompt = req['prompt'][:100] + '...' if len(req.get('prompt', '')) > 100 else req.get('prompt', '')
                    print(f"     {i}. Prompt: {prompt}")

def main():
    """Main function."""
    # Get project root
    script_dir = Path(__file__).parent.parent.parent.parent
    intermediate_dir = script_dir / "agentAnalysis" / "results" / "intermediate_data"
    
    print("\n" + "="*80)
    print("🔍 CodeRAG Intermediate Data Viewer")
    print("="*80)
    print(f"📁 Data directory: {intermediate_dir}")
    
    # List all files
    files = list_intermediate_files(intermediate_dir)
    
    if not files:
        print("\n💡 Tip: Run CodeRAG first to generate intermediate data.")
        return
    
    # Analyze LLM calls
    analyze_llm_calls(intermediate_dir)
    
    # Interactive mode
    print("\n" + "="*80)
    print("🔎 View Individual Files")
    print("="*80)
    print("\nOptions:")
    print("  - Enter a file number to view its contents")
    print("  - Enter 'q' to quit")
    
    while True:
        try:
            choice = input("\n📝 Enter your choice: ").strip().lower()
            
            if choice == 'q':
                break
            
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(files):
                    view_file(files[idx])
                else:
                    print(f"❌ Invalid number. Please enter 1-{len(files)}")
            except ValueError:
                print("❌ Please enter a number or 'q' to quit")
        
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
    
    print("\n✅ Done!\n")

if __name__ == "__main__":
    main()
