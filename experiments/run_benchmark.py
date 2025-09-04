#!/usr/bin/env python3
import os, subprocess, json

def run(app):
    env = os.environ.copy()
    env["RYU_APP"]=app
    subprocess.check_call(["python3","experiments/run_experiment.py"], env=env)

def extract(pcap, scen, out_csv):
    subprocess.check_call(["python3","pcap_tools/extract_features.py","--pcap",pcap,"--out",out_csv,"--scenario",scen])

def train(csv_path):
    env = os.environ.copy()
    env["DATA_CSV"]=csv_path
    subprocess.check_call(["python3","ml/train_models.py"], env=env)

def main():
    # 1) Rule-based run
    run("controller_apps/rule_based.py")
    extract("capture.pcap","scenario.json","dataset_rule.csv")

    # 2) Train ML baseline on the same (labelled) dataset
    train("dataset_rule.csv")

    # 3) ML-based controller run (online prediction)
    run("controller_apps/ml_based.py")
    extract("capture.pcap","scenario.json","dataset_mlrun.csv")

    # Summaries
    with open("ml/model_meta.json") as f: print("\nModel reports:", json.load(f))

    print("\nDone. Artifacts:")
    for p in ["capture.pcap","scenario.json","dataset_rule.csv","dataset_mlrun.csv",
              "ml/scaler.joblib","ml/rf_model.joblib","ml/xgb_model.joblib","ml/model_meta.json"]:
        print(" -", p)

if __name__=="__main__":
    main()
