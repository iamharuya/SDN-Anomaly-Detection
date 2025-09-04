# SDN Anomaly Detection System - Complete Deployment Guide

## Table of Contents
1. [System Overview](#system-overview)
2. [Prerequisites](#prerequisites)
3. [Installation Steps](#installation-steps)
4. [Configuration](#configuration)
5. [Model Training](#model-training)
6. [Controller Deployment](#controller-deployment)
7. [Testing Procedure](#testing-procedure)
8. [Monitoring and Maintenance](#monitoring-and-maintenance)
9. [Troubleshooting](#troubleshooting)
10. [Performance Optimization](#performance-optimization)

---

## System Overview

This guide provides comprehensive instructions for deploying the ML-based SDN anomaly detection system. The system consists of:

- **Traffic Generation**: Synthetic benign and malicious traffic
- **Feature Extraction**: Real-time flow feature extraction from PCAP files
- **ML Training**: Random Forest and XGBoost models with hyperparameter optimization
- **SDN Controller**: Ryu-based controller with real-time anomaly detection
- **Energy Monitoring**: Comprehensive energy consumption tracking
- **Dynamic Mitigation**: Automatic flow rule injection for anomaly response

---

## Prerequisites

### System Requirements
- **Operating System**: Ubuntu 20.04 LTS or later
- **Memory**: Minimum 8GB RAM (16GB recommended)
- **Storage**: Minimum 20GB free space
- **Network**: Mininet Ryu controller environment

### Software Dependencies
```bash
# System packages
sudo apt update
sudo apt install -y python3 python3-pip tcpdump hping3 mininet ryu-manager

# Python packages
pip3 install -r requirements.txt
```

### Required Python Packages
```
scikit-learn==1.3.2
xgboost==1.7.6
pandas==1.5.3
numpy==1.24.3
scapy==2.4.5
matplotlib==3.7.1
seaborn==0.12.2
joblib==1.2.0
codecarbon==2.1.4
psutil==5.9.5
```

---

## Installation Steps

### 1. Environment Setup
```bash
# Clone the repository
git clone <repository-url>
cd sdn-anomaly

# Create virtual environment
python3 -m venv .venv39
source .venv39/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install correct scikit-learn version for model compatibility
pip install scikit-learn==1.3.2
```

### 2. Network Topology Configuration
The system uses a 5-switch, 10-host hierarchical topology:
```
        s1 (Root)
       /   \
      s2    s3
     / \    / \
    h1 h2  h3 h4
        s4    s5
       / \    / \
      h5 h6  h7 h8
           h9 h10
```

### 3. Directory Structure
```
sdn-anomaly/
├── controller_apps/          # Ryu controller applications
│   ├── ml_based.py          # ML-based anomaly detection
│   ├── ml_based_simple.py   # Simplified ML-based detection
│   └── rule_based.py        # Rule-based baseline
├── experiments/             # Experiment scripts
│   ├── run_experiment.py    # Main experiment runner
│   └── run_benchmark.py     # Benchmark runner
├── ml/                      # Base ML models and training
│   ├── train_models.py      # Model training script
│   ├── rf_model_optimized.joblib
│   ├── xgb_model_optimized.joblib
│   ├── rf_model.joblib
│   ├── xgb_model.joblib
│   └── scaler.joblib
├── ml_balanced/             # Balanced dataset models (best performance)
│   ├── rf_model_optimized.joblib
│   ├── xgb_model_optimized.joblib
│   ├── scaler.joblib
│   ├── model_meta.json
│   ├── best_hyperparameters.json
│   ├── confusion_matrix_rf.png
│   ├── confusion_matrix_xgb.png
│   ├── feature_importances.png
│   ├── learning_curves_rf.png
│   ├── learning_curves_xgb.png
│   ├── roc_pr_curves.png
│   ├── detailed_energy_analysis.txt
│   ├── energy_comparison.png
│   ├── energy_efficiency_report.txt
│   └── final_evaluation_report.txt
├── ml_enhanced/             # Enhanced feature models
│   ├── rf_model_optimized.joblib
│   ├── xgb_model_optimized.joblib
│   ├── scaler.joblib
│   ├── model_meta.json
│   ├── best_hyperparameters.json
│   ├── confusion_matrix_rf.png
│   ├── confusion_matrix_xgb.png
│   ├── feature_importances.png
│   ├── learning_curves_rf.png
│   ├── learning_curves_xgb.png
│   └── roc_pr_curves.png
├── models/                  # Legacy model storage
│   ├── rf_model.joblib
│   ├── xgb_model.joblib
│   └── scaler.joblib
├── pcap_tools/              # PCAP processing tools
│   └── extract_features.py  # Feature extraction with flow sampling
├── traffic_gen/             # Traffic generation scripts
│   ├── benign_traffic.py    # Benign traffic generator
│   └── malicious_traffic.py # Malicious traffic generator
├── scripts/                 # Utility scripts
│   ├── setup_of13.sh        # OpenFlow 1.3 setup
│   └── run_all.sh          # Run all experiments
├── energy_monitor.py        # Energy monitoring module
├── test_ml_controller.py    # Testing script for 5-switch topology
├── energy_logs/             # Energy monitoring logs
├── final_reports/           # Generated reports
│   ├── final_report.html
│   ├── final_report.json
│   └── final_report.md
├── pcaps_tmp/               # Temporary PCAP files during capture
├── datasets/                # Generated datasets
│   ├── dataset_balanced.csv
│   ├── dataset.csv
│   └── dataset_optimal_split.csv
├── scenarios/               # Attack scenario configurations
│   ├── scenario_balanced_split.json
│   ├── scenario_corrected.json
│   ├── scenario_final_split.json
│   ├── scenario_optimal_split.json
│   ├── scenario_target_60_40.json
│   ├── scenario_target_split.json
│   └── scenario.json
├── capture.pcap             # Generated PCAP file
├── emissions.csv            # Energy emissions data
├── ryu.log                  # Ryu controller logs
└── generate_final_report.py # Final report generation
```

---

## Configuration

### 1. Environment Variables
Create a `.env` file:
```bash
CONTROLLER_IP=127.0.0.1
OF_PORT=6653
RYU_APP=ryu.app.simple_switch_13
PCAP=capture.pcap
SCEN_JSON=scenario.json
HTTP_PORT=8080
BENIGN_WARMUP=10
ATTACK_DUR=20
BENIGN_COOLDN=20
PCAP_MAX_PKTS=40000
MODEL_DIR=ml_balanced
```

### 2. Scenario Configuration
Edit scenario files in the root directory:
```json
# scenario_balanced_split.json
{
  "attack_windows": [
    {
      "start": 10,
      "end": 15,
      "type": "syn_flood",
      "target": "10.0.0.1",
      "host": "h2"
    },
    {
      "start": 25,
      "end": 30,
      "type": "udp_flood_p53",
      "target": "10.0.0.1",
      "host": "h3"
    },
    {
      "start": 40,
      "end": 45,
      "type": "slowloris",
      "target": "10.0.0.1",
      "host": "h4"
    }
  ]
}
```

### 3. Model Configuration
Configure model parameters in `ml/train_models.py`:
```python
# Hyperparameter ranges
param_dist_rf = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None],
    'class_weight': [None, 'balanced', {0: 1, 1: 2}]
}
```

---

## Model Training

### 1. Dataset Preparation
```bash
# Generate balanced dataset with 5-switch topology
python3 experiments/run_experiment.py

# Extract features from generated PCAP with flow sampling
python3 pcap_tools/extract_features.py \
    --pcap capture.pcap \
    --out dataset_balanced.csv \
    --scenario scenario_balanced_split.json \
    --max-flows 700
```

### 2. Model Training
```bash
# Train models with enhanced features
python3 ml/train_models.py \
    --data dataset_balanced.csv \
    --use-enhanced \
    --outdir ml_balanced

# Train base models
python3 ml/train_models.py \
    --data dataset_balanced.csv \
    --outdir ml_enhanced
```

### 3. Model Validation
The training script automatically:
- Performs hyperparameter optimization
- Generates cross-validation results
- Creates evaluation reports
- Produces visualization plots
- Saves best models and scalers

### 4. Expected Performance
- **ml_balanced (Random Forest)**: ~96.5% accuracy
- **ml_balanced (XGBoost)**: ~96.3% accuracy
- **ml_enhanced**: Enhanced feature performance
- **Enhanced Features**: Significant improvement over baseline

---

## Controller Deployment

### 1. Start Ryu Controller
```bash
# Set model directory environment variable
export MODEL_DIR=ml_balanced

# Start controller with ML-based application
ryu-manager --ofp-tcp-listen-port 6653 controller_apps/ml_based.py

# Expected success message:
# [INFO] Loaded ML model from ml_balanced/rf_model_optimized.joblib
```

### 2. Deploy Models
The controller automatically loads from `ml_balanced/`:
- `rf_model_optimized.joblib` (Random Forest model)
- `xgb_model_optimized.joblib` (XGBoost model)
- `scaler.joblib` (feature scaler)
- `model_meta.json` (feature definitions and label mapping)

### 3. Configure Detection Parameters
In `controller_apps/ml_based.py`:
```python
SCORE_EVERY_PKTS = 20        # Frequency of scoring per flow
DROP_IDLE_TIMEOUT = 120      # Flow rule timeout (seconds)
```

### 4. Monitor Controller
```bash
# Check controller logs
tail -f ryu.log

# Monitor energy metrics
ls -la energy_logs/
```

---

## Testing Procedure

### 1. ML-Based Controller Testing
```bash
# Set environment variable for model directory
export MODEL_DIR=ml_balanced

# Start Ryu controller with ML-based detection
ryu-manager --ofp-tcp-listen-port 6653 controller_apps/ml_based.py

# Expected success message:
# [INFO] Loaded ML model from ml_balanced/rf_model_optimized.joblib
```

### 2. Network Topology Testing
```bash
# Start Mininet with updated 5-switch, 10-host topology
sudo python3 test_ml_controller.py

# The script will:
# - Create 5 switches (s1-s5) and 10 hosts (h1-h10)
# - Test basic connectivity between all hosts
# - Verify controller connections to all switches
# - Keep network running for manual testing
```

### 3. Attack Generation and Mitigation Testing
```bash
# In the Mininet shell, generate attacks:

# TCP SYN flood attack from h2 to h1
h2 hping3 -S 10.0.0.1 -p 80 -i u1000 -c 50

# UDP flood attack from h3 to h1
h3 hping3 --udp 10.0.0.1 -p 53 -i u1000 -c 30

# Slowloris attack from h4 to h1
h4 slowhttptest -c 200 -H -i 20 -r 50 -t 30 -u http://10.0.0.1:8080/
```

### 4. Monitoring Detection and Mitigation
```bash
# In a separate terminal, monitor Ryu controller logs
tail -f ryu.log | grep -E "(ML BLOCKED|drop_src_ip|Abnormal)"

# Expected output:
# [WARNING] ML BLOCKED 10.0.0.2 (IPv4) prob=0.876
# [WARNING] Installed DROP for src 10.0.0.2 (IPv4)
```

### 5. Flow Rule Verification
```bash
# Check injected flow rules on switches
sudo ovs-ofctl dump-flows s1
sudo ovs-ofctl dump-flows s2
sudo ovs-ofctl dump-flows s4
sudo ovs-ofctl dump-flows s5

# Expected flow rule:
# cookie=0x0, duration=15s, table=0, n_packets=25, n_bytes=1000, priority=100,ip,in_port=2,ipv4_src=10.0.0.2 actions=drop
```

### 6. Connectivity Testing After Mitigation
```bash
# Test connectivity from unaffected hosts (should work)
h3 ping 10.0.0.1
h5 ping 10.0.0.1
h7 ping 10.0.0.1

# Test connectivity from attacking host (should be blocked)
h2 ping 10.0.0.1
```

### 7. Flow Rule Expiration Testing
```bash
# Wait for flow rules to expire (120 seconds timeout)
sleep 120

# Check if rules have been removed
sudo ovs-ofctl dump-flows s1
```

### 8. Cleanup
```bash
# Stop the controller
sudo pkill -f ryu-manager

# Stop the network (Ctrl+C in test script terminal)
```

### 9. Expected Results Summary

#### Screenshot 1: Ryu Log - ML-Based Detection
```
[INFO] Loaded ML model from ml_balanced/rf_model_optimized.joblib
[WARNING] ML BLOCKED 10.0.0.2 (IPv4) prob=0.876
[WARNING] Installed DROP for src 10.0.0.2 (IPv4)
```

#### Screenshot 2: OVS Flow Rules - Injected Drop Rule
```
cookie=0x0, duration=15s, table=0, n_packets=25, n_bytes=1000, priority=100,ip,in_port=2,ipv4_src=10.0.0.2 actions=drop
```

#### Screenshot 3: Network Topology Structure
```
        s1 (Root)
       /   \
      s2    s3
     / \    / \
    h1 h2  h3 h4
        s4    s5
       / \    / \
      h5 h6  h7 h8
           h9 h10
```

---

## Monitoring and Maintenance

### 1. Energy Monitoring
The system automatically tracks:
- CPU and memory usage
- Energy consumption in kg CO2
- Model inference time
- Detection throughput

### 2. Performance Metrics
Monitor these key metrics:
- **Detection Accuracy**: Should remain >95%
- **False Positive Rate**: Should be <2%
- **Inference Time**: Should be <10ms per flow
- **Energy Efficiency**: detections per kg CO2

### 3. Log Management
```bash
# View detection logs
grep "ML BLOCKED" ryu.log

# Check energy logs
cat energy_logs/energy_summary.csv

# Review model performance
cat ml_balanced/detailed_energy_analysis.txt
```

### 4. Maintenance Tasks
```bash
# Clean up old logs
find energy_logs/ -name "*.json" -mtime +7 -delete

# Archive old models
tar -czf models_archive_$(date +%Y%m%d).tar.gz ml_balanced/

# Update models with new data
python3 ml/train_models.py --data new_dataset.csv --use-enhanced --outdir ml_updated
```

---

## Troubleshooting

### 1. Common Issues

#### Controller Won't Start
```bash
# Check if port is in use
sudo netstat -tulpn | grep 6653

# Kill existing processes
sudo pkill -f ryu-manager
sudo pkill -f ml_based.py
```

#### Model Loading Errors
```bash
# Verify model files exist
ls -la ml_balanced/*.joblib

# Check model compatibility
python3 -c "import joblib; model = joblib.load('ml_balanced/rf_model_optimized.joblib')"
```

#### Packet Capture Issues
```bash
# Check tcpdump permissions
sudo tcpdump -i any -c 1

# Verify interface availability
ip link show
```

### 2. Performance Issues

#### High CPU Usage
```bash
# Reduce scoring frequency
# In controller_apps/ml_based.py, change:
SCORE_EVERY_PKTS = 40  # From 20 to 40
```

#### Memory Issues
```bash
# Reduce flow timeout
# In controller_apps/ml_based.py, change:
DROP_IDLE_TIMEOUT = 60  # From 120 to 60
```

### 3. Debug Mode
Enable debug logging:
```bash
# Set log level to debug
export RYU_LOG_LEVEL=DEBUG

# Start controller with debug
ryu-manager --verbose controller_apps/ml_based.py
```

---

## Performance Optimization

### 1. Model Optimization
```bash
# Retrain with optimized parameters
python3 ml/train_models.py \
    --data dataset_balanced.csv \
    --use-enhanced \
    --outdir ml_balanced \
    --n-iter=100  # More iterations for better optimization
```

### 2. Network Optimization
```bash
# Adjust packet capture settings
# In experiments/run_experiment.py, modify:
PCAP_MAX_PKTS = 20000  # Reduce packet count
per_iface = max(100, PCAP_MAX_PKTS // len(CAP_IFACES))  # Reduce per interface
```

### 3. Controller Optimization
```bash
# Optimize flow processing
# In controller_apps/ml_based.py:
- Increase batch processing
- Implement caching for frequent flows
- Use parallel processing for multiple flows
```

### 4. Energy Efficiency
```bash
# Monitor energy consumption
python3 energy_monitor.py --projectname optimized_deployment

# Generate final energy report
python3 generate_final_report.py
```

---

## Security Considerations

### 1. Controller Security
- Run controller with minimal privileges
- Use firewall rules to restrict controller access
- Implement authentication for controller API

### 2. Model Security
- Regularly update models with new attack patterns
- Validate model inputs before processing
- Monitor for model evasion attacks

### 3. Network Security
- Use encrypted communication channels
- Implement proper access controls
- Regular security audits of deployed rules

---

## Backup and Recovery

### 1. Model Backup
```bash
# Backup trained models
cp -r ml_balanced/ /backup/ml_models_$(date +%Y%m%d)/

# Backup configuration files
cp scenario*.json /backup/scenarios_$(date +%Y%m%d)/
```

### 2. System Recovery
```bash
# Restore from backup
cp -r /backup/ml_models_20231201/ml_balanced/ ./

# Restart services
sudo systemctl restart ryu-controller
```

---

## Support and Contact

For technical support:
- **Email**: support@sdn-anomaly-detection.com
- **Documentation**: [Project Wiki](wiki-url)
- **Issues**: [GitHub Issues](issues-url)

---

## Version History

- **v1.0**: Initial deployment with basic ML detection
- **v1.1**: Enhanced feature engineering and energy monitoring
- **v1.2**: Optimized model training and performance improvements
- **v1.3**: Updated to 5-switch, 10-host topology with comprehensive testing

---

*This deployment guide covers all aspects of the SDN anomaly detection system. For the latest updates and additional information, please refer to the project documentation.*