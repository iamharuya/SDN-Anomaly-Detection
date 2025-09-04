#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import psutil
import time
import threading
import json
import os
from typing import Dict, List, Optional
from codecarbon import EmissionsTracker
import numpy as np
from datetime import datetime

class EnergyMonitor:
    """
    Comprehensive energy monitoring system for tracking power consumption
    during model inference and rule-based detection operations
    """
    
    def __init__(self, project_name: str = "inference_energy", output_dir: str = "energy_logs"):
        self.project_name = project_name
        self.output_dir = output_dir
        self.tracker = EmissionsTracker(project_name=project_name, output_dir=output_dir)
        self.psutil_monitor = None
        self.energy_data = []
        self.monitoring = False
        self.start_time = None
        self.task_name = None
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
    def start_monitoring(self, task_name: str = "inference"):
        """Start energy monitoring for a specific task"""
        self.task_name = task_name
        self.monitoring = True
        self.energy_data = []
        self.start_time = time.time()
        
        # Start CodeCarbon tracking
        self.tracker.start()
        
        # Start system resource monitoring in background thread
        self.psutil_monitor = threading.Thread(target=self._monitor_system_resources)
        self.psutil_monitor.daemon = True
        self.psutil_monitor.start()
        
        print(f"[energy] Started monitoring for task: {task_name}")
        
    def stop_monitoring(self) -> Dict:
        """Stop monitoring and return comprehensive energy metrics"""
        if not self.monitoring:
            return {}
            
        self.monitoring = False
        
        # Wait for monitoring thread to finish
        if self.psutil_monitor:
            self.psutil_monitor.join(timeout=2)
        
        # Stop CodeCarbon tracking
        emissions = self.tracker.stop()
        
        # Calculate comprehensive metrics
        total_time = time.time() - self.start_time if self.start_time else 0
        total_detections = len(self.energy_data)
        
        # Calculate average system metrics
        avg_cpu = np.mean([entry['cpu_percent'] for entry in self.energy_data]) if self.energy_data else 0
        avg_memory = np.mean([entry['memory_percent'] for entry in self.energy_data]) if self.energy_data else 0
        peak_cpu = max([entry['cpu_percent'] for entry in self.energy_data]) if self.energy_data else 0
        peak_memory = max([entry['memory_percent'] for entry in self.energy_data]) if self.energy_data else 0
        
        # Energy efficiency metrics
        energy_efficiency = total_detections / emissions if emissions > 0 else 0
        detections_per_watt = total_detections / (emissions * 1000) if emissions > 0 else 0
        energy_per_detection = emissions / total_detections if total_detections > 0 else 0
        
        # Performance metrics
        throughput = total_detections / total_time if total_time > 0 else 0
        
        metrics = {
            "task": self.task_name,
            "timestamp": datetime.now().isoformat(),
            "emissions_kg_co2": emissions,
            "duration_seconds": total_time,
            "total_detections": total_detections,
            "throughput_detections_per_second": throughput,
            
            # System resource metrics
            "avg_cpu_percent": avg_cpu,
            "avg_memory_percent": avg_memory,
            "peak_cpu_percent": peak_cpu,
            "peak_memory_percent": peak_memory,
            
            # Energy efficiency metrics
            "energy_efficiency_detections_per_kg_co2": energy_efficiency,
            "detections_per_watt": detections_per_watt,
            "energy_per_detection_kg_co2": energy_per_detection,
            
            # System load metrics
            "avg_system_load": avg_cpu / 100.0,  # Convert to 0-1 scale
            "peak_system_load": peak_cpu / 100.0,
            
            # Detailed energy data
            "energy_samples": len(self.energy_data),
            "sample_interval_seconds": 1.0
        }
        
        # Save detailed energy data
        self._save_energy_data(metrics)
        
        print(f"[energy] Monitoring stopped for task: {self.task_name}")
        print(f"[energy] Total energy: {emissions:.6f} kg CO2")
        print(f"[energy] Efficiency: {energy_efficiency:.2f} detections/kg CO2")
        
        return metrics
    
    def _monitor_system_resources(self):
        """Monitor system resources in background thread"""
        while self.monitoring:
            try:
                cpu_percent = psutil.cpu_percent(interval=1)
                memory = psutil.virtual_memory()
                disk = psutil.disk_usage('/')
                network = psutil.net_io_counters()
                
                self.energy_data.append({
                    'timestamp': time.time(),
                    'cpu_percent': cpu_percent,
                    'memory_percent': memory.percent,
                    'disk_usage_percent': disk.percent,
                    'network_bytes_sent': network.bytes_sent,
                    'network_bytes_recv': network.bytes_recv,
                    'duration': 1.0
                })
                
            except Exception as e:
                print(f"[energy] Monitoring error: {e}")
                time.sleep(1)
    
    def _save_energy_data(self, metrics: Dict):
        """Save comprehensive energy data to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"energy_metrics_{self.task_name}_{timestamp}.json"
        filepath = os.path.join(self.output_dir, filename)
        
        # Prepare data for saving
        save_data = {
            "summary": metrics,
            "detailed_samples": self.energy_data,
            "system_info": {
                "cpu_count": psutil.cpu_count(),
                "memory_total_gb": psutil.virtual_memory().total / (1024**3),
                "disk_total_gb": psutil.disk_usage('/').total / (1024**3),
                "python_version": psutil.sys.version
            }
        }
        
        # Save to JSON file
        with open(filepath, 'w') as f:
            json.dump(save_data, f, indent=2, default=str)
        
        print(f"[energy] Energy data saved to: {filepath}")
        
        # Also save a summary CSV for easy analysis
        self._save_summary_csv(metrics, filename)
    
    def _save_summary_csv(self, metrics: Dict, source_filename: str):
        """Save energy metrics summary to CSV for easy analysis"""
        csv_filename = "energy_summary.csv"
        csv_filepath = os.path.join(self.output_dir, csv_filename)
        
        # Check if file exists to determine if we need to write headers
        file_exists = os.path.exists(csv_filepath)
        
        with open(csv_filepath, 'a') as f:
            if not file_exists:
                # Write header
                headers = [
                    "timestamp", "task", "emissions_kg_co2", "duration_seconds",
                    "total_detections", "throughput_detections_per_second",
                    "avg_cpu_percent", "avg_memory_percent", "peak_cpu_percent", "peak_memory_percent",
                    "energy_efficiency_detections_per_kg_co2", "detections_per_watt",
                    "energy_per_detection_kg_co2", "avg_system_load", "peak_system_load"
                ]
                f.write(",".join(headers) + "\n")
            
            # Write data row
            row = [
                metrics["timestamp"], metrics["task"], metrics["emissions_kg_co2"],
                metrics["duration_seconds"], metrics["total_detections"],
                metrics["throughput_detections_per_second"], metrics["avg_cpu_percent"],
                metrics["avg_memory_percent"], metrics["peak_cpu_percent"],
                metrics["peak_memory_percent"], metrics["energy_efficiency_detections_per_kg_co2"],
                metrics["detections_per_watt"], metrics["energy_per_detection_kg_co2"],
                metrics["avg_system_load"], metrics["peak_system_load"]
            ]
            f.write(",".join(map(str, row)) + "\n")
    
    def get_current_metrics(self) -> Dict:
        """Get current monitoring metrics without stopping"""
        if not self.monitoring or not self.energy_data:
            return {}
        
        current_time = time.time()
        total_time = current_time - self.start_time if self.start_time else 0
        total_detections = len(self.energy_data)
        
        # Get current system metrics
        cpu_percent = psutil.cpu_percent()
        memory = psutil.virtual_memory()
        
        return {
            "current_time": current_time,
            "elapsed_time": total_time,
            "total_detections": total_detections,
            "current_cpu_percent": cpu_percent,
            "current_memory_percent": memory.percent,
            "throughput": total_detections / total_time if total_time > 0 else 0
        }

def compare_energy_consumption(energy_metrics_list: List[Dict]) -> Dict:
    """
    Compare energy consumption across different approaches
    
    Args:
        energy_metrics_list: List of energy metrics dictionaries from different approaches
    
    Returns:
        Comparison analysis dictionary
    """
    if not energy_metrics_list:
        return {}
    
    comparison = {
        "approaches": [],
        "best_energy_efficiency": None,
        "best_throughput": None,
        "best_accuracy_energy_ratio": None,
        "energy_vs_performance_tradeoffs": []
    }
    
    # Find best performing approaches
    best_efficiency = 0
    best_throughput = 0
    best_accuracy_energy = 0
    
    for metrics in energy_metrics_list:
        approach = {
            "task": metrics["task"],
            "energy_efficiency": metrics["energy_efficiency_detections_per_kg_co2"],
            "throughput": metrics["throughput_detections_per_second"],
            "emissions": metrics["emissions_kg_co2"],
            "avg_cpu": metrics["avg_cpu_percent"],
            "avg_memory": metrics["avg_memory_percent"],
            "total_detections": metrics["total_detections"],
            "duration": metrics["duration_seconds"]
        }
        comparison["approaches"].append(approach)
        
        # Track best performers
        if metrics["energy_efficiency_detections_per_kg_co2"] > best_efficiency:
            best_efficiency = metrics["energy_efficiency_detections_per_kg_co2"]
            comparison["best_energy_efficiency"] = approach["task"]
        
        if metrics["throughput_detections_per_second"] > best_throughput:
            best_throughput = metrics["throughput_detections_per_second"]
            comparison["best_throughput"] = approach["task"]
    
    # Calculate energy vs performance trade-offs
    for approach in comparison["approaches"]:
        # Normalize metrics for comparison (0-1 scale)
        norm_efficiency = approach["energy_efficiency"] / best_efficiency if best_efficiency > 0 else 0
        norm_throughput = approach["throughput"] / best_throughput if best_throughput > 0 else 0
        
        tradeoff = {
            "approach": approach["task"],
            "normalized_efficiency": norm_efficiency,
            "normalized_throughput": norm_throughput,
            "harmonic_mean": 2 * (norm_efficiency * norm_throughput) / (norm_efficiency + norm_throughput) if (norm_efficiency + norm_throughput) > 0 else 0,
            "energy_per_detection": approach["emissions"] / approach["total_detections"] if approach["total_detections"] > 0 else 0
        }
        comparison["energy_vs_performance_tradeoffs"].append(tradeoff)
    
    return comparison

def generate_energy_report(comparison: Dict, output_path: str = "energy_comparison_report.txt"):
    """Generate a comprehensive energy comparison report"""
    report_lines = [
        "=" * 60,
        "ENERGY CONSUMPTION COMPARISON REPORT",
        "=" * 60,
        "",
        "APPROACHES COMPARED:",
        "-" * 30
    ]
    
    for approach in comparison["approaches"]:
        report_lines.extend([
            f"• {approach['task']}:",
            f"  - Energy Efficiency: {approach['energy_efficiency']:.2f} detections/kg CO2",
            f"  - Throughput: {approach['throughput']:.2f} detections/sec",
            f"  - Total Energy: {approach['emissions']:.6f} kg CO2",
            f"  - Avg CPU: {approach['avg_cpu']:.1f}%",
            f"  - Avg Memory: {approach['avg_memory']:.1f}%",
            ""
        ])
    
    report_lines.extend([
        "PERFORMANCE LEADERS:",
        "-" * 30,
        f"• Best Energy Efficiency: {comparison['best_energy_efficiency']}",
        f"• Best Throughput: {comparison['best_throughput']}",
        "",
        "ENERGY VS PERFORMANCE TRADE-OFFS:",
        "-" * 30
    ])
    
    for tradeoff in comparison["energy_vs_performance_tradeoffs"]:
        report_lines.extend([
            f"• {tradeoff['approach']}:",
            f"  - Harmonic Mean (Efficiency + Throughput): {tradeoff['harmonic_mean']:.3f}",
            f"  - Energy per Detection: {tradeoff['energy_per_detection']:.2e} kg CO2",
            ""
        ])
    
    report_lines.append("=" * 60)
    
    # Write report to file
    with open(output_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    print(f"[energy] Energy comparison report saved to: {output_path}")
    return '\n'.join(report_lines)

if __name__ == "__main__":
    # Example usage
    print("Energy Monitor Example Usage:")
    print("-" * 40)
    
    # Example: Monitor different approaches
    monitor = EnergyMonitor("example_comparison")
    
    # Simulate monitoring different approaches
    approaches = ["rule_based", "random_forest", "xgboost"]
    energy_metrics = []
    
    for approach in approaches:
        print(f"\nMonitoring {approach} approach...")
        monitor.start_monitoring(approach)
        
        # Simulate work (in real usage, this would be actual model inference)
        time.sleep(2)  # Simulate 2 seconds of work
        
        metrics = monitor.stop_monitoring()
        energy_metrics.append(metrics)
    
    # Compare results
    comparison = compare_energy_consumption(energy_metrics)
    report = generate_energy_report(comparison)
    
    print("\n" + "="*60)
    print("ENERGY COMPARISON REPORT")
    print("="*60)
    print(report)