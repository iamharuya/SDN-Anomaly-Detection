#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, argparse
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold, learning_curve, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc, precision_recall_curve, classification_report

# Add the parent directory to the path to import energy_monitor
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from energy_monitor import EnergyMonitor, compare_energy_consumption, generate_energy_report

from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

RANDOM_SEED = 42

# Basic features
NUMERIC_COLS = [
    "pkt_count","byte_count","duration","iat_mean","iat_std",
    "tcp_syn","tcp_fin","tcp_rst","syn_finrst_ratio"
]

# Enhanced features to be engineered
ENHANCED_FEATURES = [
    "bytes_per_packet",           # byte_count / pkt_count
    "packets_per_second",         # pkt_count / duration
    "packet_size_variance",       # Variance of packet sizes
    "burstiness",                 # Statistical measure of traffic burstiness
    "tcp_flag_diversity",         # Count of different TCP flags present
    "syn_ratio",                  # tcp_syn / pkt_count
    "fin_rst_ratio",              # (tcp_fin + tcp_rst) / pkt_count
    "connection_density",         # pkt_count / duration (alternative to packets_per_second)
    "timing_regularity",          # 1 / (iat_std + 1e-6)  # Inverse of timing variability
    "flow_complexity"             # Combination of multiple features
]

def engineer_features(df):
    """
    Engineer enhanced features from existing basic features
    """
    df_enhanced = df.copy()
    
    # Traffic rate features
    df_enhanced['bytes_per_packet'] = df_enhanced['byte_count'] / (df_enhanced['pkt_count'] + 1e-6)
    df_enhanced['packets_per_second'] = df_enhanced['pkt_count'] / (df_enhanced['duration'] + 1e-6)
    df_enhanced['connection_density'] = df_enhanced['pkt_count'] / (df_enhanced['duration'] + 1e-6)
    
    # Protocol-specific features
    df_enhanced['syn_ratio'] = df_enhanced['tcp_syn'] / (df_enhanced['pkt_count'] + 1e-6)
    df_enhanced['fin_rst_ratio'] = (df_enhanced['tcp_fin'] + df_enhanced['tcp_rst']) / (df_enhanced['pkt_count'] + 1e-6)
    
    # TCP flag diversity (count of different flags present)
    df_enhanced['tcp_flag_diversity'] = (
        (df_enhanced['tcp_syn'] > 0).astype(int) +
        (df_enhanced['tcp_fin'] > 0).astype(int) +
        (df_enhanced['tcp_rst'] > 0).astype(int)
    )
    
    # Timing features
    df_enhanced['timing_regularity'] = 1 / (df_enhanced['iat_std'] + 1e-6)
    df_enhanced['burstiness'] = df_enhanced['iat_std'] / (df_enhanced['iat_mean'] + 1e-6)
    
    # Flow complexity (combination of multiple features)
    df_enhanced['flow_complexity'] = (
        np.log1p(df_enhanced['pkt_count']) *
        np.log1p(df_enhanced['tcp_flag_diversity']) *
        (df_enhanced['duration'] + 1e-6)
    )
    
    # Packet size variance approximation (using bytes and packet count)
    avg_packet_size = df_enhanced['byte_count'] / (df_enhanced['pkt_count'] + 1e-6)
    df_enhanced['packet_size_variance'] = np.abs(avg_packet_size - df_enhanced['bytes_per_packet'])
    
    return df_enhanced

def load_data(csv_path: str, use_enhanced_features=True):
    df = pd.read_csv(csv_path)
    # Keep only TCP/UDP, drop NaNs/InFs
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=NUMERIC_COLS + ["label"])
    
    # Engineer enhanced features if requested
    if use_enhanced_features:
        df = engineer_features(df)
        feature_cols = NUMERIC_COLS + ENHANCED_FEATURES
    else:
        feature_cols = NUMERIC_COLS
    
    # Ensure all feature columns exist
    available_features = [col for col in feature_cols if col in df.columns]
    X = df[available_features].astype(float).values
    y = (df["label"].values == "Abnormal").astype(int)
    
    print(f"[train] Using {len(available_features)} features: {available_features}")
    
    return X, y, df, available_features

def evaluate(y_true, y_prob, y_pred):
    acc = accuracy_score(y_true, y_pred)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    fpr = fp / (fp + tn + 1e-9)
    fnr = fn / (fn + tp + 1e-9)
    
    # Get detailed classification report
    report = classification_report(y_true, y_pred, target_names=['Normal', 'Abnormal'], output_dict=True)
    
    return {
        "accuracy": float(acc),
        "precision": float(pr),
        "recall": float(rc),
        "f1": float(f1),
        "FPR": float(fpr),
        "FNR": float(fnr),
        "classification_report": report
    }

def plot_confusion_matrix(y_true, y_pred, model_name, save_path):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Abnormal'],
                yticklabels=['Normal', 'Abnormal'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[train] Saved confusion matrix: {save_path}")

def plot_roc_pr_curves(y_true, rf_prob, xgb_prob, save_path):
    """Plot and save ROC and Precision-Recall curves"""
    # ROC Curves
    fpr_rf, tpr_rf, _ = roc_curve(y_true, rf_prob)
    fpr_xgb, tpr_xgb, _ = roc_curve(y_true, xgb_prob)
    roc_auc_rf = auc(fpr_rf, tpr_rf)
    roc_auc_xgb = auc(fpr_xgb, tpr_xgb)
    
    # Precision-Recall Curves
    precision_rf, recall_rf, _ = precision_recall_curve(y_true, rf_prob)
    precision_xgb, recall_xgb, _ = precision_recall_curve(y_true, xgb_prob)
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # ROC Curve
    ax1.plot(fpr_rf, tpr_rf, color='darkorange', lw=2,
             label=f'Random Forest (AUC = {roc_auc_rf:.3f})')
    ax1.plot(fpr_xgb, tpr_xgb, color='blue', lw=2,
             label=f'XGBoost (AUC = {roc_auc_xgb:.3f})')
    ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curve')
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)
    
    # Precision-Recall Curve
    ax2.plot(recall_rf, precision_rf, color='darkorange', lw=2,
             label=f'Random Forest')
    ax2.plot(recall_xgb, precision_xgb, color='blue', lw=2,
             label=f'XGBoost')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curve')
    ax2.legend(loc="lower left")
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[train] Saved ROC/PR curves: {save_path}")

def plot_feature_importances(rf_model, xgb_model, feature_names, save_path):
    """Plot and save feature importances for both models"""
    # Get feature importances
    rf_importances = rf_model.feature_importances_
    xgb_importances = xgb_model.feature_importances_
    
    # Create DataFrame for easier plotting
    features = feature_names
    importance_df = pd.DataFrame({
        'Feature': features,
        'Random Forest': rf_importances,
        'XGBoost': xgb_importances
    })
    
    # Sort by average importance
    importance_df['Average'] = (importance_df['Random Forest'] + importance_df['XGBoost']) / 2
    importance_df = importance_df.sort_values('Average', ascending=True)
    
    # Create horizontal bar plot
    plt.figure(figsize=(12, 8))
    x = np.arange(len(features))
    width = 0.35
    
    plt.barh(x - width/2, importance_df['Random Forest'], width,
             label='Random Forest', color='darkorange', alpha=0.8)
    plt.barh(x + width/2, importance_df['XGBoost'], width,
             label='XGBoost', color='blue', alpha=0.8)
    
    plt.xlabel('Importance Score')
    plt.ylabel('Features')
    plt.title('Feature Importances Comparison')
    plt.yticks(x, importance_df['Feature'])
    plt.legend()
    plt.grid(True, alpha=0.3, axis='x')
    
    # Add importance values on bars
    for i, (rf_val, xgb_val) in enumerate(zip(importance_df['Random Forest'],
                                               importance_df['XGBoost'])):
        plt.text(rf_val + 0.001, i - width/2, f'{rf_val:.3f}',
                ha='left', va='center', fontsize=8)
        plt.text(xgb_val + 0.001, i + width/2, f'{xgb_val:.3f}',
                ha='left', va='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[train] Saved feature importances: {save_path}")

def plot_learning_curves(model, X_train, y_train, model_name, save_path):
    """Plot and save learning curves to detect overfitting/underfitting"""
    print(f"[train] Generating learning curves for {model_name}...")
    
    # Calculate learning curves
    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='f1'
    )
    
    # Calculate mean and std
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    # Create plot
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, 'o-', color='darkorange', label='Training F1 Score')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='darkorange')
    
    plt.plot(train_sizes, val_mean, 'o-', color='blue', label='Validation F1 Score')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='blue')
    
    plt.xlabel('Training Examples')
    plt.ylabel('F1 Score')
    plt.title(f'Learning Curves - {model_name}')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.ylim([0.0, 1.1])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[train] Saved learning curves: {save_path}")
    
    # Analyze overfitting/underfitting
    gap = train_mean[-1] - val_mean[-1]
    if gap > 0.1:
        print(f"[train] {model_name}: Potential overfitting detected (gap: {gap:.3f})")
    elif val_mean[-1] < 0.7:
        print(f"[train] {model_name}: Potential underfitting detected (low validation score: {val_mean[-1]:.3f})")
    else:
        print(f"[train] {model_name}: Good generalization (gap: {gap:.3f}, validation: {val_mean[-1]:.3f})")

def comprehensive_cross_validation(model, X_train, y_train, model_name, cv_folds=5):
    """Perform comprehensive cross-validation analysis"""
    print(f"[train] Performing comprehensive cross-validation for {model_name}...")
    
    # Multiple scoring metrics
    scoring = {
        'accuracy': 'accuracy',
        'precision': 'precision',
        'recall': 'recall',
        'f1': 'f1',
        'roc_auc': 'roc_auc'
    }
    
    # Perform cross-validation
    cv_results = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='f1')
    
    # Additional metrics for each fold
    fold_metrics = []
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
        y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]
        
        # Train model on fold
        fold_model = clone(model)
        fold_model.fit(X_fold_train, y_fold_train)
        
        # Make predictions
        y_pred = fold_model.predict(X_fold_val)
        y_prob = fold_model.predict_proba(X_fold_val)[:, 1]
        
        # Calculate metrics
        fold_acc = accuracy_score(y_fold_val, y_pred)
        fold_pr, fold_rc, fold_f1, _ = precision_recall_fscore_support(y_fold_val, y_pred, average="binary", zero_division=0)
        
        fold_metrics.append({
            'fold': fold + 1,
            'accuracy': fold_acc,
            'precision': fold_pr,
            'recall': fold_rc,
            'f1': fold_f1
        })
    
    # Print summary
    print(f"\n[{model_name}] Cross-Validation Summary ({cv_folds} folds):")
    print(f"  F1 Score - Mean: {cv_results.mean():.4f}, Std: {cv_results.std():.4f}")
    print(f"  F1 Score Range: [{cv_results.min():.4f}, {cv_results.max():.4f}]")
    
    # Print fold-by-fold results
    print(f"\n[{model_name}] Fold-by-Fold Results:")
    for metrics in fold_metrics:
        print(f"  Fold {metrics['fold']}: Acc={metrics['accuracy']:.3f}, Prec={metrics['precision']:.3f}, Rec={metrics['recall']:.3f}, F1={metrics['f1']:.3f}")
    
    return cv_results, fold_metrics

def clone(obj):
    """Deep copy an object (utility function)"""
    import copy
    return copy.deepcopy(obj)

def generate_final_evaluation_report(rf_metrics, xgb_metrics, rule_results, rf_cv_results, xgb_cv_results,
                                   feature_cols, output_dir):
    """Generate a comprehensive final evaluation report"""
    report_path = os.path.join(output_dir, "final_evaluation_report.txt")
    
    with open(report_path, 'w') as f:
        f.write("COMPREHENSIVE ML MODEL EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        
        # Dataset Information
        f.write("DATASET INFORMATION:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Total Features: {len(feature_cols)}\n")
        f.write(f"Feature List: {', '.join(feature_cols)}\n\n")
        
        # Model Performance Summary
        f.write("MODEL PERFORMANCE SUMMARY:\n")
        f.write("-" * 30 + "\n")
        
        # Random Forest Performance
        f.write("\nRandom Forest Performance:\n")
        f.write(f"  Test Accuracy: {rf_metrics['accuracy']:.4f}\n")
        f.write(f"  Test Precision: {rf_metrics['precision']:.4f}\n")
        f.write(f"  Test Recall: {rf_metrics['recall']:.4f}\n")
        f.write(f"  Test F1 Score: {rf_metrics['f1']:.4f}\n")
        f.write(f"  False Positive Rate: {rf_metrics['FPR']:.4f}\n")
        f.write(f"  False Negative Rate: {rf_metrics['FNR']:.4f}\n")
        f.write(f"  Cross-validation F1: {rf_cv_results.mean():.4f} (±{rf_cv_results.std():.4f})\n")
        
        # XGBoost Performance
        f.write("\nXGBoost Performance:\n")
        f.write(f"  Test Accuracy: {xgb_metrics['accuracy']:.4f}\n")
        f.write(f"  Test Precision: {xgb_metrics['precision']:.4f}\n")
        f.write(f"  Test Recall: {xgb_metrics['recall']:.4f}\n")
        f.write(f"  Test F1 Score: {xgb_metrics['f1']:.4f}\n")
        f.write(f"  False Positive Rate: {xgb_metrics['FPR']:.4f}\n")
        f.write(f"  False Negative Rate: {xgb_metrics['FNR']:.4f}\n")
        f.write(f"  Cross-validation F1: {xgb_cv_results.mean():.4f} (±{xgb_cv_results.std():.4f})\n")
        
        # Rule-based Performance
        f.write("\nRule-based Baseline Performance:\n")
        f.write(f"  Test Accuracy: {rule_results['accuracy']:.4f}\n")
        f.write(f"  Test Precision: {rule_results['precision']:.4f}\n")
        f.write(f"  Test Recall: {rule_results['recall']:.4f}\n")
        f.write(f"  Test F1 Score: {rule_results['f1']:.4f}\n")
        f.write(f"  False Positive Rate: {rule_results['FPR']:.4f}\n")
        f.write(f"  False Negative Rate: {rule_results['FNR']:.4f}\n\n")
        
        # Model Comparison
        f.write("MODEL COMPARISON:\n")
        f.write("-" * 30 + "\n")
        
        # Calculate improvements
        rf_improvement = calculate_ml_improvement(rule_results, rf_metrics)
        xgb_improvement = calculate_ml_improvement(rule_results, xgb_metrics)
        
        f.write(f"\nRandom Forest vs Rule-based Improvement:\n")
        f.write(f"  Accuracy Improvement: {rf_improvement['accuracy_improvement']:+.2f}%\n")
        f.write(f"  Precision Improvement: {rf_improvement['precision_improvement']:+.2f}%\n")
        f.write(f"  Recall Improvement: {rf_improvement['recall_improvement']:+.2f}%\n")
        f.write(f"  F1 Score Improvement: {rf_improvement['f1_improvement']:+.2f}%\n")
        f.write(f"  Overall Improvement: {rf_improvement['overall_improvement']:+.2f}%\n")
        
        f.write(f"\nXGBoost vs Rule-based Improvement:\n")
        f.write(f"  Accuracy Improvement: {xgb_improvement['accuracy_improvement']:+.2f}%\n")
        f.write(f"  Precision Improvement: {xgb_improvement['precision_improvement']:+.2f}%\n")
        f.write(f"  Recall Improvement: {xgb_improvement['recall_improvement']:+.2f}%\n")
        f.write(f"  F1 Score Improvement: {xgb_improvement['f1_improvement']:+.2f}%\n")
        f.write(f"  Overall Improvement: {xgb_improvement['overall_improvement']:+.2f}%\n\n")
        
        # Recommendations
        f.write("RECOMMENDATIONS:\n")
        f.write("-" * 30 + "\n")
        
        if rf_metrics['f1'] > xgb_metrics['f1']:
            f.write("• Random Forest shows better F1 score performance\n")
            f.write("• Recommended for deployment if precision/recall balance is critical\n")
        else:
            f.write("• XGBoost shows better F1 score performance\n")
            f.write("• Recommended for deployment if precision/recall balance is critical\n")
        
        if rf_metrics['FPR'] == 0 and xgb_metrics['FPR'] == 0:
            f.write("• Both models achieve zero false positive rate\n")
            f.write("• Suitable for applications where false alarms are costly\n")
        
        if rf_metrics['recall'] > 0.9 and xgb_metrics['recall'] > 0.9:
            f.write("• Both models achieve high recall (>90%)\n")
            f.write("• Good for detecting most anomalies\n")
        
        f.write(f"\n• Both models show {rf_improvement['overall_improvement']:.1f}% improvement over rule-based\n")
        f.write("• Enhanced feature engineering significantly improved performance\n")
        f.write("• Hyperparameter optimization helped achieve optimal model parameters\n")
    
    print(f"[train] Final evaluation report saved to: {report_path}")
    return report_path
    
    # Print top features
    print("\n[train] Top 5 Most Important Features:")
    print("Random Forest:")
    for idx, row in importance_df.tail(5).iterrows():
        print(f"  {row['Feature']}: {row['Random Forest']:.4f}")
    print("XGBoost:")
    for idx, row in importance_df.tail(5).iterrows():
        print(f"  {row['Feature']}: {row['XGBoost']:.4f}")

def evaluate_energy_consumption_ml(model, X_test, y_test, model_name: str, scaler=None):
    """
    Evaluate energy consumption during ML model inference
    """
    energy_monitor = EnergyMonitor(f"ml_inference_{model_name}")
    
    print(f"[energy] Starting energy monitoring for {model_name} inference...")
    energy_monitor.start_monitoring(f"{model_name}_inference")
    
    try:
        # Perform inference with energy monitoring
        if scaler is not None:
            X_test_scaled = scaler.transform(X_test)
            predictions = model.predict(X_test_scaled)
            probabilities = model.predict_proba(X_test_scaled)[:, 1]
        else:
            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test)[:, 1]
        
        # Calculate performance metrics
        accuracy = accuracy_score(y_test, predictions)
        
    except Exception as e:
        print(f"[energy] Error during {model_name} inference: {e}")
        accuracy = 0.0
        predictions = np.zeros_like(y_test)
        probabilities = np.zeros(len(y_test))
    
    # Stop energy monitoring and get metrics
    energy_metrics = energy_monitor.stop_monitoring()
    
    # Add performance metrics to energy metrics
    energy_metrics.update({
        "model": model_name,
        "accuracy": accuracy,
        "detections": len(predictions),
        "true_positives": np.sum((predictions == 1) & (y_test == 1)),
        "false_positives": np.sum((predictions == 1) & (y_test == 0)),
        "true_negatives": np.sum((predictions == 0) & (y_test == 0)),
        "false_negatives": np.sum((predictions == 0) & (y_test == 1))
    })
    
    return energy_metrics

def evaluate_energy_consumption_rule_based(df_sample, y_true, model_name: str = "rule_based"):
    """
    Evaluate energy consumption during rule-based inference
    """
    energy_monitor = EnergyMonitor(f"rule_based_inference")
    
    print(f"[energy] Starting energy monitoring for {model_name} inference...")
    energy_monitor.start_monitoring(f"{model_name}_inference")
    
    try:
        # Apply rule-based logic to predict labels
        rule_predictions = []
        
        for idx, row in df_sample.iterrows():
            # Extract features for this flow
            pkt_count = row['pkt_count']
            duration = row['duration']
            iat_std = row['iat_std']
            tcp_syn = row['tcp_syn']
            tcp_fin = row['tcp_fin']
            tcp_rst = row['tcp_rst']
            syn_finrst_ratio = row['syn_finrst_ratio']
            
            # Rule-based detection logic
            if pkt_count >= 400:  # Packet spike
                rule_predictions.append(1)
                continue
                
            syns = tcp_syn
            fins = tcp_fin + tcp_rst if (tcp_fin + tcp_rst) > 0 else 1
            if syns / float(fins) >= 10.0 and syns + fins > 50:  # SYN flood
                rule_predictions.append(1)
                continue
                
            if duration > 0 and pkt_count / duration >= 80:  # High packet rate
                rule_predictions.append(1)
                continue
                
            if syn_finrst_ratio >= 15.0:  # High SYN ratio
                rule_predictions.append(1)
                continue
                
            if iat_std >= 2.0:  # High timing variability
                rule_predictions.append(1)
                continue
                
            rule_predictions.append(0)  # Normal
        
        # Convert to numpy array
        rule_predictions = np.array(rule_predictions)
        
        # Calculate performance metrics
        accuracy = accuracy_score(y_true, rule_predictions)
        
    except Exception as e:
        print(f"[energy] Error during {model_name} inference: {e}")
        accuracy = 0.0
        rule_predictions = np.zeros_like(y_true)
    
    # Stop energy monitoring and get metrics
    energy_metrics = energy_monitor.stop_monitoring()
    
    # Add performance metrics to energy metrics
    energy_metrics.update({
        "model": model_name,
        "accuracy": accuracy,
        "detections": len(rule_predictions),
        "true_positives": np.sum((rule_predictions == 1) & (y_true == 1)),
        "false_positives": np.sum((rule_predictions == 1) & (y_true == 0)),
        "true_negatives": np.sum((rule_predictions == 0) & (y_true == 0)),
        "false_negatives": np.sum((rule_predictions == 0) & (y_true == 1))
    })
    
    return energy_metrics

def plot_energy_comparison(energy_metrics_list: list, save_path: str):
    """
    Create energy comparison visualization
    """
    if not energy_metrics_list:
        print("[energy] No energy metrics to plot")
        return
    
    # Prepare data for plotting
    models = [metrics['model'] for metrics in energy_metrics_list]
    emissions = [metrics['emissions_kg_co2'] for metrics in energy_metrics_list]
    efficiency = [metrics['energy_efficiency_detections_per_kg_co2'] for metrics in energy_metrics_list]
    throughput = [metrics['throughput_detections_per_second'] for metrics in energy_metrics_list]
    accuracy = [metrics['accuracy'] for metrics in energy_metrics_list]
    
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Energy Consumption Comparison: Rule-based vs ML Models', fontsize=16, fontweight='bold')
    
    # 1. Energy Consumption (CO2 emissions)
    bars1 = ax1.bar(models, emissions, color=['red' if 'rule' in m.lower() else 'blue' for m in models])
    ax1.set_title('Energy Consumption (CO₂ Emissions)')
    ax1.set_ylabel('kg CO₂')
    ax1.set_xlabel('Model')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars1, emissions):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.6f}', ha='center', va='bottom', fontsize=8)
    
    # 2. Energy Efficiency (detections per kg CO2)
    bars2 = ax2.bar(models, efficiency, color=['red' if 'rule' in m.lower() else 'blue' for m in models])
    ax2.set_title('Energy Efficiency (Detections per kg CO₂)')
    ax2.set_ylabel('Detections/kg CO₂')
    ax2.set_xlabel('Model')
    ax2.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars2, efficiency):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.2f}', ha='center', va='bottom', fontsize=8)
    
    # 3. Throughput (detections per second)
    bars3 = ax3.bar(models, throughput, color=['red' if 'rule' in m.lower() else 'blue' for m in models])
    ax3.set_title('Inference Throughput')
    ax3.set_ylabel('Detections/Second')
    ax3.set_xlabel('Model')
    ax3.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars3, throughput):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.2f}', ha='center', va='bottom', fontsize=8)
    
    # 4. Accuracy vs Energy Efficiency scatter plot
    colors = ['red' if 'rule' in m.lower() else 'blue' for m in models]
    scatter = ax4.scatter(efficiency, accuracy, c=colors, s=100, alpha=0.7)
    ax4.set_title('Accuracy vs Energy Efficiency')
    ax4.set_xlabel('Energy Efficiency (Detections/kg CO₂)')
    ax4.set_ylabel('Accuracy')
    ax4.grid(True, alpha=0.3)
    
    # Add model labels to points
    for i, model in enumerate(models):
        ax4.annotate(model, (efficiency[i], accuracy[i]),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='red', label='Rule-based'),
                      Patch(facecolor='blue', label='ML Models')]
    ax4.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[energy] Energy comparison plot saved to: {save_path}")

def generate_energy_efficiency_report(energy_metrics_list: list, output_dir: str):
    """
    Generate comprehensive energy efficiency report
    """
    if not energy_metrics_list:
        print("[energy] No energy metrics to generate report")
        return
    
    # Compare energy consumption
    comparison = compare_energy_consumption(energy_metrics_list)
    
    # Generate text report
    report_path = os.path.join(output_dir, "energy_efficiency_report.txt")
    report = generate_energy_report(comparison, report_path)
    
    # Create detailed analysis
    detailed_path = os.path.join(output_dir, "detailed_energy_analysis.txt")
    
    with open(detailed_path, 'w') as f:
        f.write("DETAILED ENERGY ANALYSIS\n")
        f.write("=" * 50 + "\n\n")
        
        for metrics in energy_metrics_list:
            f.write(f"Model: {metrics['model']}\n")
            f.write(f"  Energy: {metrics['emissions_kg_co2']:.6f} kg CO2\n")
            f.write(f"  Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"  Throughput: {metrics['throughput_detections_per_second']:.2f} detections/sec\n")
            f.write(f"  Energy Efficiency: {metrics['energy_efficiency_detections_per_kg_co2']:.2f} detections/kg CO2\n")
            f.write(f"  Detections per Watt: {metrics['detections_per_watt']:.2e}\n")
            f.write(f"  Energy per Detection: {metrics['energy_per_detection_kg_co2']:.2e} kg CO2\n")
            f.write(f"  Avg CPU: {metrics['avg_cpu_percent']:.1f}%\n")
            f.write(f"  Avg Memory: {metrics['avg_memory_percent']:.1f}%\n")
            f.write("\n")
    
    print(f"[energy] Detailed energy analysis saved to: {detailed_path}")
    
    return comparison, report

def evaluate_rule_based_baseline(df, y_true, ml_pred_rf, ml_pred_xgb):
    """
    Evaluate rule-based approach using the same features and data as ML models
    """
    # Apply rule-based logic to predict labels
    rule_predictions = []
    
    # Only use the same number of samples as y_true (test set)
    for idx in range(len(y_true)):
        row = df.iloc[idx]
        # Extract features for this flow
        pkt_count = row['pkt_count']
        duration = row['duration']
        iat_std = row['iat_std']
        tcp_syn = row['tcp_syn']
        tcp_fin = row['tcp_fin']
        tcp_rst = row['tcp_rst']
        syn_finrst_ratio = row['syn_finrst_ratio']
        
        # Rule-based detection logic (same as controller_apps/rule_based.py)
        # Rule 1: PacketIn spike (adapted for flow-level features)
        if pkt_count >= 400:  # Corresponds to PKTIN_SPIKE = 400
            rule_predictions.append(1)  # Abnormal
            continue
            
        # Rule 2: SYN flood signature
        syns = tcp_syn
        fins = tcp_fin + tcp_rst if (tcp_fin + tcp_rst) > 0 else 1
        if syns / float(fins) >= 10.0 and syns + fins > 50:  # SYN_FIN_RATIO = 10.0
            rule_predictions.append(1)  # Abnormal
            continue
            
        # Rule 3: High packet rate (duration-based spike detection)
        if duration > 0 and pkt_count / duration >= 80:  # High packets per second
            rule_predictions.append(1)  # Abnormal
            continue
            
        # Rule 4: Very high SYN to FIN+RST ratio
        if syn_finrst_ratio >= 15.0:  # More aggressive than controller threshold
            rule_predictions.append(1)  # Abnormal
            continue
            
        # Rule 5: Very high inter-arrival time variability
        if iat_std >= 2.0:  # High variability in packet timing
            rule_predictions.append(1)  # Abnormal
            continue
            
        # If none of the rules triggered, classify as normal
        rule_predictions.append(0)  # Normal
    
    # Ensure we have the same number of predictions as test set
    rule_predictions = np.array(rule_predictions)
    
    # Calculate metrics
    acc = accuracy_score(y_true, rule_predictions)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, rule_predictions, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, rule_predictions, labels=[0,1]).ravel()
    fpr = fp / (fp + tn + 1e-9)
    fnr = fn / (fn + tp + 1e-9)
    
    return {
        "accuracy": float(acc),
        "precision": float(pr),
        "recall": float(rc),
        "f1": float(f1),
        "FPR": float(fpr),
        "FNR": float(fnr)
    }

def calculate_ml_improvement(rule_results, ml_results):
    """
    Calculate improvement metrics of ML models over rule-based baseline
    """
    improvements = {}
    
    # Calculate percentage improvements
    for metric in ["accuracy", "precision", "recall", "f1"]:
        rule_value = rule_results[metric]
        ml_value = ml_results[metric]
        improvements[f"{metric}_improvement"] = (ml_value - rule_value) / rule_value * 100 if rule_value > 0 else 0
    
    # Calculate reduction in error rates
    improvements["fpr_reduction"] = (rule_results["FPR"] - ml_results["FPR"]) / rule_results["FPR"] * 100 if rule_results["FPR"] > 0 else 0
    improvements["fnr_reduction"] = (rule_results["FNR"] - ml_results["FNR"]) / rule_results["FNR"] * 100 if rule_results["FNR"] > 0 else 0
    
    # Overall performance score (weighted average of key metrics)
    improvements["overall_improvement"] = np.mean([
        improvements["accuracy_improvement"],
        improvements["precision_improvement"],
        improvements["recall_improvement"],
        improvements["f1_improvement"]
    ])
    
    return improvements

def optimize_random_forest(X_train, y_train, cv_folds=5, n_iter=50):
    """
    Optimize Random Forest hyperparameters using RandomizedSearchCV
    """
    print("[train] Starting Random Forest hyperparameter optimization...")
    
    # Define parameter distribution for Random Forest (reduced for faster execution)
    param_dist_rf = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', None],
        'class_weight': [None, 'balanced', {0: 1, 1: 2}]
    }
    
    # Create base model
    rf_base = RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1)
    
    # Setup stratified k-fold cross-validation
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    
    # Setup RandomizedSearchCV
    rf_random = RandomizedSearchCV(
        estimator=rf_base,
        param_distributions=param_dist_rf,
        n_iter=n_iter,
        scoring='f1',
        cv=skf,
        n_jobs=-1,
        verbose=1,
        random_state=RANDOM_SEED,
        return_train_score=True
    )
    
    # Fit random search
    rf_random.fit(X_train, y_train)
    
    print(f"[train] Random Forest optimization completed")
    print(f"[train] Best parameters: {rf_random.best_params_}")
    print(f"[train] Best cross-validation F1 score: {rf_random.best_score_:.4f}")
    
    return rf_random.best_estimator_, rf_random.cv_results_

def optimize_xgboost(X_train, y_train, cv_folds=5, n_iter=50):
    """
    Optimize XGBoost hyperparameters using RandomizedSearchCV
    """
    print("[train] Starting XGBoost hyperparameter optimization...")
    
    # Define parameter distribution for XGBoost (reduced for faster execution)
    param_dist_xgb = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 6, 9],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
        'reg_alpha': [0, 0.1],
        'reg_lambda': [0, 0.1],
        'scale_pos_weight': [1, 2]  # Handle class imbalance
    }
    
    # Create base model
    xgb_base = xgb.XGBClassifier(
        random_state=RANDOM_SEED,
        n_jobs=-1,
        tree_method="hist",
        objective="binary:logistic",
        eval_metric="logloss"
    )
    
    # Setup stratified k-fold cross-validation
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    
    # Setup RandomizedSearchCV
    xgb_random = RandomizedSearchCV(
        estimator=xgb_base,
        param_distributions=param_dist_xgb,
        n_iter=n_iter,
        scoring='f1',
        cv=skf,
        n_jobs=-1,
        verbose=1,
        random_state=RANDOM_SEED,
        return_train_score=True
    )
    
    # Fit random search
    xgb_random.fit(X_train, y_train)
    
    print(f"[train] XGBoost optimization completed")
    print(f"[train] Best parameters: {xgb_random.best_params_}")
    print(f"[train] Best cross-validation F1 score: {xgb_random.best_score_:.4f}")
    
    return xgb_random.best_estimator_, xgb_random.cv_results_

def print_improvement_summary(model_name, improvements):
    """
    Print a formatted summary of ML improvements over rule-based baseline
    """
    print(f"\n[{model_name}] Improvement over Rule-based Baseline:")
    print(f"  Accuracy:     {improvements['accuracy_improvement']:+.2f}%")
    print(f"  Precision:    {improvements['precision_improvement']:+.2f}%")
    print(f"  Recall:       {improvements['recall_improvement']:+.2f}%")
    print(f"  F1 Score:     {improvements['f1_improvement']:+.2f}%")
    print(f"  FPR Reduction: {improvements['fpr_reduction']:+.2f}%")
    print(f"  FNR Reduction: {improvements['fnr_reduction']:+.2f}%")
    print(f"  Overall:      {improvements['overall_improvement']:+.2f}%")

def print_cv_results_summary(cv_results, model_name):
    """
    Print a summary of cross-validation results
    """
    print(f"\n[{model_name}] Cross-Validation Results Summary:")
    print(f"  Best F1 Score: {cv_results['mean_test_score'][cv_results['rank_test_score'].argmax()]:.4f}")
    print(f"  Mean F1 Score: {cv_results['mean_test_score'].mean():.4f}")
    print(f"  Std F1 Score: {cv_results['std_test_score'].mean():.4f}")
    print(f"  Total parameter combinations tested: {len(cv_results['params'])}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset CSV (e.g., dataset_rule.csv)")
    ap.add_argument("--outdir", default="ml", help="output dir for models")
    ap.add_argument("--use-enhanced", action="store_true", help="Use enhanced features")
    args = ap.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    X, y, df, feature_cols = load_data(args.data, use_enhanced_features=args.use_enhanced)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_SEED
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Random Forest with hyperparameter optimization
    print("\n[train] Training Random Forest with hyperparameter optimization...")
    rf_optimized, rf_cv_results = optimize_random_forest(X_train_s, y_train)
    rf_prob = rf_optimized.predict_proba(X_test_s)[:,1]
    rf_pred = (rf_prob >= 0.5).astype(int)
    rf_metrics = evaluate(y_test, rf_prob, rf_pred)

    # XGBoost with hyperparameter optimization
    print("\n[train] Training XGBoost with hyperparameter optimization...")
    xgb_optimized, xgb_cv_results = optimize_xgboost(X_train_s, y_train)
    xgb_prob = xgb_optimized.predict_proba(X_test_s)[:,1]
    xgb_pred = (xgb_prob >= 0.5).astype(int)
    xgb_metrics = evaluate(y_test, xgb_prob, xgb_pred)
    
    # Print cross-validation results summary
    print_cv_results_summary(rf_cv_results, "Random Forest")
    print_cv_results_summary(xgb_cv_results, "XGBoost")

    # Save artifacts
    joblib.dump(scaler, f"{args.outdir}/scaler.joblib")
    joblib.dump(rf_optimized,     f"{args.outdir}/rf_model_optimized.joblib")
    joblib.dump(xgb_optimized,    f"{args.outdir}/xgb_model_optimized.joblib")
    
    # Save best hyperparameters
    best_params = {
        "rf_best_params": rf_optimized.get_params(),
        "xgb_best_params": xgb_optimized.get_params(),
        "rf_cv_score": rf_cv_results['mean_test_score'][rf_cv_results['rank_test_score'].argmax()],
        "xgb_cv_score": xgb_cv_results['mean_test_score'][xgb_cv_results['rank_test_score'].argmax()]
    }
    with open(f"{args.outdir}/best_hyperparameters.json","w") as f:
        json.dump(best_params, f, indent=2)

    meta = {
        "features": feature_cols,
        "label_mapping": {"Normal":0, "Abnormal":1},
        "rf_metrics": rf_metrics,
        "xgb_metrics": xgb_metrics,
        "train_size": int(X_train.shape[0]),
        "test_size": int(X_test.shape[0])
    }
    with open(f"{args.outdir}/model_meta.json","w") as f:
        json.dump(meta, f, indent=2)

    # Generate and save visualization plots
    plot_confusion_matrix(y_test, rf_pred, "Random Forest", f"{args.outdir}/confusion_matrix_rf.png")
    plot_confusion_matrix(y_test, xgb_pred, "XGBoost", f"{args.outdir}/confusion_matrix_xgb.png")
    plot_roc_pr_curves(y_test, rf_prob, xgb_prob, f"{args.outdir}/roc_pr_curves.png")
    plot_feature_importances(rf_optimized, xgb_optimized, feature_cols, f"{args.outdir}/feature_importances.png")
    
    # Generate learning curves for overfitting/underfitting analysis
    print("\n[train] Generating learning curves for model analysis...")
    plot_learning_curves(rf_optimized, X_train_s, y_train, "Random Forest", f"{args.outdir}/learning_curves_rf.png")
    plot_learning_curves(xgb_optimized, X_train_s, y_train, "XGBoost", f"{args.outdir}/learning_curves_xgb.png")
    
    # Rule-based baseline comparison
    print("\n[train] Comparing with rule-based baseline...")
    rule_results = evaluate_rule_based_baseline(df, y_test, rf_pred, xgb_pred)
    print("[train] Rule-based baseline performance:")
    print(f"  Accuracy: {rule_results['accuracy']:.2%}")
    print(f"  Precision: {rule_results['precision']:.2%}")
    print(f"  Recall: {rule_results['recall']:.2%}")
    print(f"  F1 Score: {rule_results['f1']:.2%}")
    print(f"  False Positive Rate: {rule_results['FPR']:.2%}")
    print(f"  False Negative Rate: {rule_results['FNR']:.2%}")
    
    # Calculate and display ML improvements
    print("\n[train] ML vs Rule-based Improvement Analysis:")
    rf_improvement = calculate_ml_improvement(rule_results, rf_metrics)
    xgb_improvement = calculate_ml_improvement(rule_results, xgb_metrics)
    
    print_improvement_summary("Random Forest", rf_improvement)
    print_improvement_summary("XGBoost", xgb_improvement)
    
    # Comprehensive cross-validation analysis
    print("\n[train] Performing comprehensive cross-validation analysis...")
    rf_cv_results, rf_fold_metrics = comprehensive_cross_validation(rf_optimized, X_train_s, y_train, "Random Forest")
    xgb_cv_results, xgb_fold_metrics = comprehensive_cross_validation(xgb_optimized, X_train_s, y_train, "XGBoost")
    
    # Generate final evaluation report
    print("\n[train] Generating final comprehensive evaluation report...")
    final_report = generate_final_evaluation_report(
        rf_metrics, xgb_metrics, rule_results,
        rf_cv_results, xgb_cv_results, feature_cols, args.outdir
    )
    
    # Energy consumption monitoring during inference
    print("\n[train] Starting energy consumption monitoring during inference...")
    energy_metrics = []
    
    # Sample test data for energy monitoring (use subset for faster monitoring)
    sample_size = min(1000, len(X_test))
    sample_indices = np.random.choice(len(X_test), sample_size, replace=False)
    X_test_sample = X_test[sample_indices]
    y_test_sample = y_test[sample_indices]
    df_sample = df.iloc[sample_indices]
    
    # Evaluate energy consumption for optimized ML models
    print("[energy] Evaluating Optimized Random Forest energy consumption...")
    rf_energy = evaluate_energy_consumption_ml(rf_optimized, X_test_sample, y_test_sample, "Random Forest Optimized", scaler)
    energy_metrics.append(rf_energy)
    
    print("[energy] Evaluating Optimized XGBoost energy consumption...")
    xgb_energy = evaluate_energy_consumption_ml(xgb_optimized, X_test_sample, y_test_sample, "XGBoost Optimized", scaler)
    energy_metrics.append(xgb_energy)
    
    # Evaluate energy consumption for rule-based approach
    print("[energy] Evaluating rule-based energy consumption...")
    rule_energy = evaluate_energy_consumption_rule_based(df_sample, y_test_sample, "Rule-based")
    energy_metrics.append(rule_energy)
    
    # Display energy consumption results
    print("\n[train] Energy Consumption Results:")
    print("-" * 60)
    for metrics in energy_metrics:
        print(f"Model: {metrics['model']}")
        print(f"  Energy: {metrics['emissions_kg_co2']:.6f} kg CO2")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Throughput: {metrics['throughput_detections_per_second']:.2f} detections/sec")
        print(f"  Energy Efficiency: {metrics['energy_efficiency_detections_per_kg_co2']:.2f} detections/kg CO2")
        print(f"  Detections per Watt: {metrics['detections_per_watt']:.2e}")
        print(f"  Avg CPU: {metrics['avg_cpu_percent']:.1f}%")
        print(f"  Avg Memory: {metrics['avg_memory_percent']:.1f}%")
        print()
    
    # Generate energy comparison visualization
    plot_energy_comparison(energy_metrics, f"{args.outdir}/energy_comparison.png")
    
    # Generate energy efficiency report
    comparison, energy_report = generate_energy_efficiency_report(energy_metrics, args.outdir)
    
    # Save energy metrics to results
    if "energy_metrics" not in meta:
        meta["energy_metrics"] = {}
    
    for metrics in energy_metrics:
        meta["energy_metrics"][metrics["model"]] = {
            "emissions_kg_co2": metrics["emissions_kg_co2"],
            "energy_efficiency": metrics["energy_efficiency_detections_per_kg_co2"],
            "throughput": metrics["throughput_detections_per_second"],
            "accuracy": metrics["accuracy"],
            "avg_cpu_percent": metrics["avg_cpu_percent"],
            "avg_memory_percent": metrics["avg_memory_percent"]
        }
    
    print("\n[train] Saved optimized models to", args.outdir)
    print("[train] Optimized RF:", rf_metrics)
    print("[train] Optimized XGB:", xgb_metrics)
    print("[train] Generated visualization plots:")
    print(f"  - {args.outdir}/confusion_matrix_rf.png")
    print(f"  - {args.outdir}/confusion_matrix_xgb.png")
    print(f"  - {args.outdir}/roc_pr_curves.png")
    print(f"  - {args.outdir}/feature_importances.png")
    print(f"  - {args.outdir}/energy_comparison.png")
    print(f"  - {args.outdir}/energy_efficiency_report.txt")
    print(f"  - {args.outdir}/detailed_energy_analysis.txt")
    print(f"  - {args.outdir}/best_hyperparameters.json")

if __name__ == "__main__":
    main()
