#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ipv4, ipv6, tcp, udp

import os, time, math, joblib, numpy as np
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from energy_monitor import EnergyMonitor

MODEL_DIR = os.environ.get("ML_DIR", "ml")
MODEL_NAME = os.environ.get("ML_MODEL", "rf_model.joblib")  # or xgb_model.joblib
SCALER_NAME = "scaler.joblib"

# Features must match train_models.py
NUMERIC_COLS = [
    "pkt_count","byte_count","duration","iat_mean","iat_std",
    "tcp_syn","tcp_fin","tcp_rst","syn_finrst_ratio"
]

SCORE_EVERY_PKTS = 20        # frequency of scoring per flow
DROP_IDLE_TIMEOUT = 120      # seconds

class MLBasedSwitch(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # L2 learning
        self.mac_to_port = {}
        # Flow stats keyed by (src,dst,proto,sport,dport,ipver)
        self.flows = {}
        # Load scaler + model with error handling
        try:
            self.scaler = joblib.load(os.path.join(MODEL_DIR, SCALER_NAME))
            self.model  = joblib.load(os.path.join(MODEL_DIR, MODEL_NAME))
            self.logger.info("Loaded ML model from %s/%s", MODEL_DIR, MODEL_NAME)
        except Exception as e:
            self.logger.error("Failed to load ML model: %s", e)
            self.logger.info("Using rule-based fallback mode")
            self.scaler = None
            self.model = None
        
        # Energy monitoring for ML-based detection (optional)
        try:
            self.energy_monitor = EnergyMonitor("ml_based_detection")
            self.detection_count = 0
            self.energy_enabled = True
            self.start_time = time.time()
            self.energy_metrics = {
                "total_detections": 0,
                "total_energy": 0.0,
                "avg_cpu_percent": 0.0,
                "avg_memory_percent": 0.0,
                "detection_timestamps": [],
                "model_inference_time": []
            }
        except Exception as e:
            print(f"[WARN] Energy monitoring disabled: {e}")
            self.energy_monitor = None
            self.energy_enabled = False
            self.detection_count = 0
            self.start_time = time.time()
            self.energy_metrics = {}

    def add_flow(self, datapath, priority, match, actions, idle=0, hard=0):
        ofp = datapath.ofproto; parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(datapath=datapath, priority=priority, match=match,
                                instructions=inst, idle_timeout=idle, hard_timeout=hard)
        datapath.send_msg(mod)

    def drop_src_ip(self, datapath, src_ip, ip_version=4):
        parser = datapath.ofproto_parser
        match = None
        if ip_version == 4:
            match = parser.OFPMatch(eth_type=0x0800, ipv4_src=src_ip)
        else:
            match = parser.OFPMatch(eth_type=0x86DD, ipv6_src=src_ip)
        self.add_flow(datapath, priority=100, match=match, actions=[], idle=DROP_IDLE_TIMEOUT)
        self.logger.warning("Installed DROP for src %s (IPv%d)", src_ip, ip_version)

    def _update_flow(self, key, now, pkt_len, is_tcp=False, tcp_flags=0):
        f = self.flows.get(key)
        if not f:
            f = {
                "first_ts": now, "last_ts": now, "pkt_times": [],
                "pkt_count": 0, "byte_count": 0,
                "tcp_syn": 0, "tcp_fin": 0, "tcp_rst": 0
            }
            self.flows[key] = f
        f["pkt_count"] += 1
        f["byte_count"] += pkt_len
        f["last_ts"] = now
        f["pkt_times"].append(now)
        if is_tcp:
            if tcp_flags & 0x02: f["tcp_syn"] += 1
            if tcp_flags & 0x01: f["tcp_fin"] += 1
            if tcp_flags & 0x04: f["tcp_rst"] += 1
        return f

    def _features_from_flow(self, f):
        duration = max(0.0, f["last_ts"] - f["first_ts"])
        times = f["pkt_times"]
        iats = [t2 - t1 for t1, t2 in zip(times[:-1], times[1:])] if len(times) >= 2 else []
        iat_mean = float(sum(iats)/len(iats)) if iats else 0.0
        if len(iats) <= 1:
            iat_std = 0.0
        else:
            m = iat_mean
            var = sum((x-m)**2 for x in iats) / (len(iats)-1)
            iat_std = math.sqrt(var)
        syn, fin, rst = f["tcp_syn"], f["tcp_fin"], f["tcp_rst"]
        denom = (fin + rst) if (fin + rst) > 0 else 1.0
        ratio = syn / denom
        return np.array([[f["pkt_count"], f["byte_count"], duration,
                          iat_mean, iat_std, syn, fin, rst, ratio]], dtype=float)

    def _score_and_mitigate(self, datapath, src_ip, ipver, f):
        # Check if model is available
        if self.model is None or self.scaler is None:
            # Rule-based fallback: detect high packet rates
            if f["pkt_count"] > 50:  # Simple threshold for demonstration
                self.drop_src_ip(datapath, src_ip, ip_version=ipver)
                self.logger.warning("Rule-based BLOCKED %s (IPv%d) high_packet_rate=%d", src_ip, ipver, f["pkt_count"])
                return True, 1.0  # High confidence for rule-based detection
            return False, 0.0
        
        # Start energy monitoring for ML inference (if enabled)
        if self.energy_enabled and self.energy_monitor:
            self.energy_monitor.start_monitoring(f"ml_inference_{self.detection_count}")
        
        inference_start = time.time()
        detection_triggered = False
        
        try:
            X = self._features_from_flow(f)
            Xs = self.scaler.transform(X)
            prob = self.model.predict_proba(Xs)[:,1][0]
            pred = int(prob >= 0.5)
            
            if pred == 1:
                self.drop_src_ip(datapath, src_ip, ip_version=ipver)
                detection_triggered = True
                self.detection_count += 1
                
        finally:
            # Stop energy monitoring and record metrics (if enabled)
            if self.energy_enabled and self.energy_monitor:
                energy_data = self.energy_monitor.stop_monitoring()
                inference_time = time.time() - inference_start
                
                # Update energy metrics
                self.energy_metrics["total_detections"] += 1
                self.energy_metrics["total_energy"] += energy_data["emissions_kg_co2"]
                self.energy_metrics["detection_timestamps"].append(time.time())
                self.energy_metrics["model_inference_time"].append(inference_time)
                
                # Calculate running averages
                if self.energy_metrics["total_detections"] > 0:
                    self.energy_metrics["avg_cpu_percent"] = (
                        self.energy_metrics["avg_cpu_percent"] * (self.energy_metrics["total_detections"] - 1) +
                        energy_data["avg_cpu_percent"]
                    ) / self.energy_metrics["total_detections"]
                    
                    self.energy_metrics["avg_memory_percent"] = (
                        self.energy_metrics["avg_memory_percent"] * (self.energy_metrics["total_detections"] - 1) +
                        energy_data["avg_memory_percent"]
                    ) / self.energy_metrics["total_detections"]
                
                # Log energy metrics periodically
                if self.detection_count % 10 == 0:  # Log every 10 inferences
                    avg_inference_time = (
                        sum(self.energy_metrics["model_inference_time"]) /
                        len(self.energy_metrics["model_inference_time"])
                    )
                    self.logger.info(f"[ENERGY] ML inference #{self.detection_count}: "
                                   f"Energy={energy_data['emissions_kg_co2']:.6f}kg CO2, "
                                   f"CPU={energy_data['avg_cpu_percent']:.1f}%, "
                                   f"Memory={energy_data['avg_memory_percent']:.1f}%, "
                                   f"Inference_time={inference_time*1000:.2f}ms, "
                                   f"Avg_inference_time={avg_inference_time*1000:.2f}ms")
            elif self.energy_enabled:
                # Energy monitoring disabled, just track inference time
                inference_time = time.time() - inference_start
                if "model_inference_time" not in self.energy_metrics:
                    self.energy_metrics["model_inference_time"] = []
                self.energy_metrics["model_inference_time"].append(inference_time)
        
        if detection_triggered:
            return True, prob
        return False, prob

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in(self, ev):
        msg = ev.msg; dp = msg.datapath
        ofp = dp.ofproto; parser = dp.ofproto_parser
        in_port = msg.match['in_port']
        dpid = dp.id
        self.mac_to_port.setdefault(dpid, {})

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)
        if eth is None:
            return

        # L2 learning
        src_mac = eth.src; dst_mac = eth.dst
        self.mac_to_port[dpid][src_mac] = in_port
        out_port = self.mac_to_port[dpid].get(dst_mac, ofp.OFPP_FLOOD)
        actions = [parser.OFPActionOutput(out_port)]

        # Flow key extraction
        now = time.time()
        ipver = None; src_ip = None; dst_ip = None; proto = None; sport = 0; dport = 0
        is_tcp = False; flags = 0

        ip4 = pkt.get_protocol(ipv4.ipv4)
        ip6 = pkt.get_protocol(ipv6.ipv6)

        if ip4:
            ipver = 4; src_ip = ip4.src; dst_ip = ip4.dst
        elif ip6:
            ipver = 6; src_ip = ip6.src; dst_ip = ip6.dst

        if ipver:
            ptcp = pkt.get_protocol(tcp.tcp)
            pudp = pkt.get_protocol(udp.udp)
            if ptcp:
                proto = "TCP"; sport = ptcp.src_port; dport = ptcp.dst_port
                is_tcp = True; flags = ptcp.bits
            elif pudp:
                proto = "UDP"; sport = pudp.src_port; dport = pudp.dst_port
            else:
                proto = "OTHER"

            key = (src_ip, dst_ip, proto, sport, dport, ipver)
            f = self._update_flow(key, now, len(msg.data), is_tcp=is_tcp, tcp_flags=flags)

            # Score periodically
            if f["pkt_count"] % SCORE_EVERY_PKTS == 0 and proto in ("TCP","UDP"):
                blocked, prob = self._score_and_mitigate(dp, src_ip, ipver, f)
                if blocked:
                    self.logger.warning("ML BLOCKED %s (IPv%d) prob=%.3f", src_ip, ipver, prob)

        # Install unicast flow when known
        if out_port != ofp.OFPP_FLOOD:
            match = parser.OFPMatch(in_port=in_port, eth_dst=dst_mac, eth_src=src_mac)
            self.add_flow(dp, priority=1, match=match, actions=actions, idle=30)

        # Send packet out
        out = parser.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id,
                                  in_port=in_port, actions=actions,
                                  data=None if msg.buffer_id != ofp.OFP_NO_BUFFER else msg.data)
        dp.send_msg(out)
    
    def get_energy_metrics(self):
        """Get accumulated energy metrics"""
        if not self.energy_enabled or not self.energy_metrics:
            return {
                "total_detections": 0,
                "total_energy_kg_co2": 0.0,
                "avg_cpu_percent": 0.0,
                "avg_memory_percent": 0.0,
                "energy_per_detection": 0.0,
                "avg_inference_time_ms": 0.0,
                "detection_rate": 0.0,
                "status": "disabled"
            }
        
        avg_inference_time = (
            sum(self.energy_metrics["model_inference_time"]) /
            len(self.energy_metrics["model_inference_time"])
        ) if self.energy_metrics.get("model_inference_time") else 0
        
        return {
            "total_detections": self.energy_metrics.get("total_detections", 0),
            "total_energy_kg_co2": self.energy_metrics.get("total_energy", 0.0),
            "avg_cpu_percent": self.energy_metrics.get("avg_cpu_percent", 0.0),
            "avg_memory_percent": self.energy_metrics.get("avg_memory_percent", 0.0),
            "energy_per_detection": (
                self.energy_metrics.get("total_energy", 0.0) / self.energy_metrics.get("total_detections", 1)
                if self.energy_metrics.get("total_detections", 0) > 0 else 0.0
            ),
            "avg_inference_time_ms": avg_inference_time * 1000,
            "detection_rate": (
                self.energy_metrics.get("total_detections", 0) / (time.time() - self.start_time)
                if hasattr(self, 'start_time') and self.start_time > 0 else 0.0
            ),
            "status": "enabled"
        }
    
    def save_energy_metrics(self, filepath="ml_based_energy_metrics.json"):
        """Save energy metrics to file"""
        import json
        
        metrics = self.get_energy_metrics()
        metrics["timestamp"] = time.time()
        
        if self.energy_enabled and self.energy_metrics:
            metrics["detection_history"] = self.energy_metrics.get("detection_timestamps", [])
            metrics["inference_time_history"] = self.energy_metrics.get("model_inference_time", [])
        else:
            metrics["detection_history"] = []
            metrics["inference_time_history"] = []
        
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        self.logger.info(f"[ENERGY] Saved energy metrics to {filepath}")
        return metrics
