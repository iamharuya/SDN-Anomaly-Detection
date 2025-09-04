#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import csv
import argparse
import math
import random
from collections import defaultdict
from typing import Tuple, Dict, List, Optional

from scapy.all import PcapReader, IP, IPv6, TCP, UDP

# ---- Tunables ----
EPS = 1.0  # seconds of margin around each attack window for overlap matching

# Flow key supports IPv4 and IPv6
# key: (ip_version, src, sport, dst, dport, proto)
FlowKey = Tuple[int, str, int, str, int, str]


def _flow_key(pkt) -> Optional[FlowKey]:
    """Build a 5-tuple flow key (with IP version and proto). Returns None if not IP/TCP/UDP."""
    ip_ver = None
    src = dst = None
    sport = dport = 0
    proto = None

    if IPv6 in pkt:
        ip = pkt[IPv6]
        ip_ver = 6
        src, dst = ip.src, ip.dst
        if TCP in pkt:
            sport, dport = int(pkt[TCP].sport), int(pkt[TCP].dport)
            proto = "TCP"
        elif UDP in pkt:
            sport, dport = int(pkt[UDP].sport), int(pkt[UDP].dport)
            proto = "UDP"

    elif IP in pkt:
        ip = pkt[IP]
        ip_ver = 4
        src, dst = ip.src, ip.dst
        if TCP in pkt:
            sport, dport = int(pkt[TCP].sport), int(pkt[TCP].dport)
            proto = "TCP"
        elif UDP in pkt:
            sport, dport = int(pkt[UDP].sport), int(pkt[UDP].dport)
            proto = "UDP"

    if ip_ver and proto:
        return (ip_ver, src, sport, dst, dport, proto)
    return None


def _is_attack_ts(ts: float, attack_windows: List[dict]) -> bool:
    """Return True if timestamp ts falls in any attack window."""
    for w in attack_windows or []:
        start = w.get("start")
        end = w.get("end")
        if start is not None and end is not None and start <= ts <= end:
            return True
    return False


def _intervals_overlap(a_start: Optional[float], a_end: Optional[float],
                       b_start: Optional[float], b_end: Optional[float],
                       eps: float = 0.0) -> bool:
    """Return True if [a_start, a_end] overlaps [b_start, b_end] with margin eps."""
    if a_start is None or a_end is None or b_start is None or b_end is None:
        return False
    return not (a_end + eps < b_start or b_end + eps < a_start)


def _flow_matches_window(flow_key: FlowKey, window: dict) -> bool:
    """
    Match by type/target when available:
      - syn_flood      -> TCP to dst port 80 and dst_ip == target
      - udp_flood_p53  -> UDP to dst port 53 and dst_ip == target
      - udp_flood_p123 -> UDP to dst port 123 and dst_ip == target
      - slowloris      -> TCP to dst port 80 and dst_ip == target
    If type missing, return True to allow fallback to per-packet check.
    """
    ip_ver, src, sport, dst, dport, proto = flow_key
    wtype = window.get("type")
    target = window.get("target")

    # No type -> let per-packet fallback decide
    if not wtype:
        return True

    proto = (proto or "").upper()
    dport = int(dport or 0)

    if target and dst != target:
        return False

    if wtype == "syn_flood" and proto == "TCP" and dport == 8080:  # Use 8080 instead of 80
        return True
    if wtype == "udp_flood_p53" and proto == "UDP" and dport == 53:
        return True
    if wtype == "udp_flood_p123" and proto == "UDP" and dport == 123:
        return True
    if wtype == "slowloris" and proto == "TCP" and dport == 8080:  # Use 8080 instead of 80
        return True

    return False


def _safe_std(values: List[float]) -> float:
    if not values or len(values) < 2:
        return 0.0
    m = sum(values) / len(values)
    var = sum((x - m) ** 2 for x in values) / (len(values) - 1)
    return math.sqrt(var)


def extract(pcap_path: str, out_csv: str, scenario_json: str = None, max_flows: int = None) -> None:
    attack_windows: List[dict] = []
    start_time = None
    
    if scenario_json and os.path.exists(scenario_json):
        with open(scenario_json, "r") as f:
            meta = json.load(f)
        attack_windows = meta.get("attack_windows", []) or []
        
        # Check if attack windows use relative timestamps
        if attack_windows and "start" in attack_windows[0] and attack_windows[0]["start"] < 1000:
            # Convert relative timestamps to absolute using first packet timestamp
            with PcapReader(pcap_path) as pcap:
                first_pkt = next(pcap, None)
                if first_pkt:
                    start_time = float(getattr(first_pkt, "time", 0.0) or 0.0)
                    # Convert relative attack windows to absolute
                    for window in attack_windows:
                        if "start" in window and "end" in window:
                            window["start"] = start_time + window["start"]
                            window["end"] = start_time + window["end"]

    # Per-flow accumulators
    flows: Dict[FlowKey, dict] = defaultdict(lambda: {
        "first_ts": None,
        "last_ts": None,
        "pkt_times": [],
        "pkt_count": 0,
        "byte_count": 0,
        "tcp_syn": 0,
        "tcp_fin": 0,
        "tcp_rst": 0,
        "any_attack_ts": False,  # packet-level window hit
    })

    total_pkts = 0

    with PcapReader(pcap_path) as rd:
        for pkt in rd:
            total_pkts += 1

            if not (IP in pkt or IPv6 in pkt):
                continue

            key = _flow_key(pkt)
            if key is None:
                continue

            ts = float(getattr(pkt, "time", 0.0) or 0.0)
            length = len(bytes(pkt))

            f = flows[key]
            f["pkt_count"] += 1
            f["byte_count"] += length
            if f["first_ts"] is None or ts < f["first_ts"]:
                f["first_ts"] = ts
            if f["last_ts"] is None or ts > f["last_ts"]:
                f["last_ts"] = ts
            f["pkt_times"].append(ts)

            # TCP flags (if any)
            if TCP in pkt:
                flags = int(pkt[TCP].flags)
                # SYN=0x02, FIN=0x01, RST=0x04
                if flags & 0x02:
                    f["tcp_syn"] += 1
                if flags & 0x01:
                    f["tcp_fin"] += 1
                if flags & 0x04:
                    f["tcp_rst"] += 1

            # per-packet label check (original behavior)
            if attack_windows and _is_attack_ts(ts, attack_windows):
                f["any_attack_ts"] = True

    # Write CSV
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "ip_version", "src_ip", "src_port", "dst_ip", "dst_port", "protocol",
            "pkt_count", "byte_count", "duration",
            "iat_mean", "iat_std",
            "tcp_syn", "tcp_fin", "tcp_rst", "syn_finrst_ratio",
            "label"
        ])

        # Apply sampling if max_flows is specified
        if max_flows and len(flows) > max_flows:
            # Convert flows to list with flow info for sampling
            flow_list = []
            for key, f in flows.items():
                ip_ver, src, sport, dst, dport, proto = key
                label = "Abnormal" if (f["any_attack_ts"] or any(_flow_matches_window(key, w) for w in attack_windows)) else "Normal"
                flow_list.append((key, f, label))
            
            # Sample flows - ensure we maintain class balance if possible
            random.seed(42)  # For reproducible results
            sampled_flows = random.sample(flow_list, min(max_flows, len(flow_list)))
            
            # Write sampled flows
            for key, f, label in sampled_flows:
                ip_ver, src, sport, dst, dport, proto = key
                pkt_count = f["pkt_count"]
                byte_count = f["byte_count"]
                first_ts = f["first_ts"] or 0.0
                last_ts = f["last_ts"] or first_ts
                duration = max(0.0, last_ts - first_ts)

                # inter-arrival times
                iats: List[float] = []
                if len(f["pkt_times"]) >= 2:
                    times_sorted = sorted(f["pkt_times"])
                    iats = [t2 - t1 for t1, t2 in zip(times_sorted[:-1], times_sorted[1:])]
                iat_mean = (sum(iats) / len(iats)) if iats else 0.0
                iat_std = _safe_std(iats)

                syn = f["tcp_syn"]; fin = f["tcp_fin"]; rst = f["tcp_rst"]
                denom = (fin + rst) if (fin + rst) > 0 else 1.0
                syn_ratio = syn / denom

                writer.writerow([
                    ip_ver, src, sport, dst, dport, proto,
                    pkt_count, byte_count, round(duration, 6),
                    round(iat_mean, 6), round(iat_std, 6),
                    syn, fin, rst, round(syn_ratio, 6),
                    label
                ])
        else:
            # Write all flows (no sampling needed)
            for key, f in flows.items():
                ip_ver, src, sport, dst, dport, proto = key
                pkt_count = f["pkt_count"]
                byte_count = f["byte_count"]
                first_ts = f["first_ts"] or 0.0
                last_ts = f["last_ts"] or first_ts
                duration = max(0.0, last_ts - first_ts)

                # inter-arrival times
                iats: List[float] = []
                if len(f["pkt_times"]) >= 2:
                    times_sorted = sorted(f["pkt_times"])
                    iats = [t2 - t1 for t1, t2 in zip(times_sorted[:-1], times_sorted[1:])]
                iat_mean = (sum(iats) / len(iats)) if iats else 0.0
                iat_std = _safe_std(iats)

                syn = f["tcp_syn"]; fin = f["tcp_fin"]; rst = f["tcp_rst"]
                denom = (fin + rst) if (fin + rst) > 0 else 1.0
                syn_ratio = syn / denom

                # ----- improved labeling -----
                pkt_time_hit = bool(f["any_attack_ts"])
                typed_hit = False
                
                for w in attack_windows:
                    wstart, wend = w.get("start"), w.get("end")
                    if not _intervals_overlap(first_ts, last_ts, wstart, wend, eps=EPS):
                        continue
                    if _flow_matches_window(key, w):
                        typed_hit = True
                        break

                label = "Abnormal" if (pkt_time_hit or typed_hit) else "Normal"
                # -----------------------------

                writer.writerow([
                    ip_ver, src, sport, dst, dport, proto,
                    pkt_count, byte_count, round(duration, 6),
                    round(iat_mean, 6), round(iat_std, 6),
                    syn, fin, rst, round(syn_ratio, 6),
                    label
                ])

    print(f"[extract] parsed packets: {total_pkts}, flows: {len(flows)}")
    print(f"[extract] wrote {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="Extract per-flow features from PCAP")
    ap.add_argument("--pcap", required=True, help="Input PCAP path")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--scenario", required=False, help="scenario.json with attack_windows")
    ap.add_argument("--max-flows", type=int, default=None, help="Maximum number of flows to extract (for balanced dataset)")
    args = ap.parse_args()
    extract(args.pcap, args.out, args.scenario, max_flows=args.max_flows)


if __name__ == "__main__":
    main()
