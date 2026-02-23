#!/usr/bin/env python3
"""
Complete analysis including both client-side (remote) and server-side (e2e) data.
"""

import pandas as pd
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

def analyze_csv(csv_path, label):
    """Analyze a single CSV file."""
    if not csv_path.exists():
        print(f"⚠️  {label} file not found: {csv_path}")
        return None
    
    if csv_path.stat().st_size == 0:
        print(f"⚠️  {label} file is empty")
        return None
    
    # Read CSV without header
    df = pd.read_csv(csv_path, header=None, names=[
        'timestamp', 'request_id', 'parent_service', 'func_name', 'delay', 'call_id', 'parent_call_id'
    ])
    
    if len(df) == 0:
        print(f"⚠️  {label} has no data")
        return None
    
    return df

def main():
    print("="*80)
    print("🔬 Complete CodeRAG Agent Performance Analysis")
    print("="*80)
    print()
    
    # Paths
    client_dir = project_root / "agentAnalysis" / "results" / "monitor_data"
    server_dir = project_root / "agentAnalysis" / "results" / "server_monitor_data"
    
    client_remote = client_dir / "remote_delay.csv"
    server_e2e = server_dir / "e2e_delay.csv"
    
    print(f"📁 Client data directory: {client_dir}")
    print(f"📁 Server data directory: {server_dir}")
    print()
    
    # Analyze client remote delay
    print("="*80)
    print("🌐 CLIENT-SIDE ANALYSIS (Remote HTTP Calls)")
    print("="*80)
    print()
    
    client_df = analyze_csv(client_remote, "Client remote_delay.csv")
    if client_df is not None:
        print(f"📈 Total remote calls: {len(client_df)}")
        print(f"⏱️  Total remote time: {client_df['delay'].sum():.2f}s")
        print(f"⏱️  Average remote delay: {client_df['delay'].mean():.3f}s")
        print(f"⏱️  Median remote delay: {client_df['delay'].median():.3f}s")
        print(f"⏱️  Max remote delay: {client_df['delay'].max():.3f}s")
        print(f"⏱️  Min remote delay: {client_df['delay'].min():.3f}s")
        print()
        
        # Per-service stats
        stats = client_df.groupby('func_name')['delay'].agg(['count', 'mean', 'sum', 'max'])
        stats = stats.sort_values('sum', ascending=False)
        stats.columns = ['Count', 'Avg(s)', 'Total(s)', 'Max(s)']
        print("📋 Client Remote Call Statistics:")
        print(stats.to_string())
        print()
    
    # Analyze server e2e delay
    print("="*80)
    print("🖥️  SERVER-SIDE ANALYSIS (E2E Processing Time)")
    print("="*80)
    print()
    
    server_df = analyze_csv(server_e2e, "Server e2e_delay.csv")
    if server_df is not None:
        print(f"📈 Total function calls: {len(server_df)}")
        print(f"⏱️  Total processing time: {server_df['delay'].sum():.2f}s")
        print(f"⏱️  Average processing time: {server_df['delay'].mean():.3f}s")
        print(f"⏱️  Median processing time: {server_df['delay'].median():.3f}s")
        print(f"⏱️  Max processing time: {server_df['delay'].max():.3f}s")
        print(f"⏱️  Min processing time: {server_df['delay'].min():.3f}s")
        print()
        
        # Per-service stats
        stats = server_df.groupby('func_name')['delay'].agg(['count', 'mean', 'sum', 'max'])
        stats = stats.sort_values('sum', ascending=False)
        stats.columns = ['Count', 'Avg(s)', 'Total(s)', 'Max(s)']
        print("📋 Server E2E Processing Statistics:")
        print(stats.to_string())
        print()
    
    # Compare if both datasets exist
    if client_df is not None and server_df is not None:
        print("="*80)
        print("⚖️  NETWORK OVERHEAD ANALYSIS")
        print("="*80)
        print()
        
        # Merge on func_name to compare
        client_stats = client_df.groupby('func_name')['delay'].agg(['mean', 'count']).reset_index()
        client_stats.columns = ['func_name', 'client_mean', 'client_count']
        
        server_stats = server_df.groupby('func_name')['delay'].agg(['mean', 'count']).reset_index()
        server_stats.columns = ['func_name', 'server_mean', 'server_count']
        
        comparison = pd.merge(client_stats, server_stats, on='func_name', how='outer')
        comparison['overhead'] = comparison['client_mean'] - comparison['server_mean']
        comparison['overhead_pct'] = (comparison['overhead'] / comparison['server_mean'] * 100).round(1)
        
        comparison = comparison.sort_values('overhead', ascending=False)
        
        print("📊 Network Overhead per Service:")
        print()
        print(f"{'Service':<60} {'Client(s)':<10} {'Server(s)':<10} {'Overhead(s)':<12} {'Overhead(%)'}")
        print("-" * 110)
        
        for _, row in comparison.iterrows():
            service_name = row['func_name'].split('.')[-1]
            print(f"{service_name:<60} {row['client_mean']:>9.3f}  {row['server_mean']:>9.3f}  {row['overhead']:>11.3f}  {row['overhead_pct']:>9.1f}%")
        
        print()
        print(f"📌 Average network overhead: {comparison['overhead'].mean():.3f}s ({comparison['overhead_pct'].mean():.1f}%)")
        print(f"📌 Total network overhead: {comparison['overhead'].sum():.3f}s")
        print()
    
    print("="*80)
    print("✅ Analysis complete!")
    print("="*80)

if __name__ == "__main__":
    main()
