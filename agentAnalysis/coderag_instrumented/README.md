# CodeRAG Agent Analysis - Usage Guide

## 📋 Overview

This instrumentation enables performance monitoring of CodeRAG's LLM calls using the `fast_service` framework. It collects:
- **Remote delay** (client-side): HTTP call latency including network overhead
- **E2E delay** (server-side): Pure LLM processing time
- **Intermediate data**: All requests and responses for debugging

## 🚀 Quick Start

### 1. Run with Monitoring

```bash
cd /Users/lexiezhou/Desktop/CodeRAG
./agentAnalysis/coderag_instrumented/run_all.sh /path/to/your/code/repository
```

Wait for the prompt:
```
💭 Enter your query:
```

Enter your query, e.g.:
```
what is this project about
```

Type `exit` when done.

### 2. Analyze Results

```bash
# Complete analysis (client + server data)
agentAnalysis/bin/python agentAnalysis/coderag_instrumented/analysis/analyze_full.py

# Or use the simple analysis script (client data only)
./agentAnalysis/coderag_instrumented/analyze.sh
```

## 📊 Understanding the Data

### Collected Data Locations

**Client-side (main program):**
- `agentAnalysis/results/monitor_data/remote_delay.csv` - HTTP call latency
- `agentAnalysis/results/intermediate_data/` - Request/response logs

**Server-side (LLM service):**
- `agentAnalysis/results/server_monitor_data/e2e_delay.csv` - Processing time
- `agentAnalysis/results/server_intermediate_data/` - Server I/O logs

### Metrics Explained

- **Remote Delay**: Client measures HTTP request → response time
  - Includes: network, serialization, LLM processing
  
- **E2E Delay**: Server measures function start → function end
  - Includes: only LLM processing (no network)
  
- **Network Overhead**: `remote_delay - e2e_delay`
  - Shows microservice architecture cost

## 🔧 Configuration

### Main Configuration
- `agentAnalysis/coderag_instrumented/config/main-orchestrator.yml` - Client monitoring
- `agentAnalysis/coderag_instrumented/config/llm-service.yml` - Server monitoring

### Key Settings

```yaml
client_mode: true          # Enable client mode
monitor: true              # Enable monitoring
store_intermediate: true   # Store request/response data
```

## 🎯 5 Monitored LLM Services

1. **query_analyzer_llm** - Analyzes user queries
2. **cypher_generator_llm** - Generates graph queries
3. **sufficiency_evaluator_llm** - Evaluates information sufficiency
4. **query_refinement_llm** - Refines queries for next iteration
5. **response_generator_llm** - Generates final answer

