"""
Service manager for fast_service integration.

Provides centralized FastServiceManager instance and setup utilities.
"""

from fast_service import FastServiceManager

# Global service manager instance
fast_service_manager = FastServiceManager()

def setup_monitoring():
    """
    Initialize monitoring in client mode.
    
    Should be called at application startup before any monitored functions are invoked.
    """
    from fast_service import FastServiceConfig
    import os
    from pathlib import Path
    
    print("  📂 Loading monitoring configuration...")
    
    # Get project root
    project_root = Path(__file__).parent.parent.parent
    config_path = project_root / "agentAnalysis" / "coderag_instrumented" / "config" / "main-orchestrator.yml"
    
    print(f"  📄 Config file: {config_path}")
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    print("  ⚙️  Setting up fast_service client mode...")
    config = FastServiceConfig.load_from_file(str(config_path))
    fast_service_manager.setup_client_mode(config)
    
    print(f"  ✅ Monitoring initialized!")
    print(f"  💾 Data will be saved to: {config.monitor_storage.store_dir}")
