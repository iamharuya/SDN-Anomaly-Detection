# controller_apps/rule_based.py
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, CONFIG_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ipv4, tcp, udp
import time
from collections import defaultdict, deque
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from energy_monitor import EnergyMonitor

WINDOW_SEC = 5
PKTIN_SPIKE = 400           # allow more bursty benign traffic
SYN_FIN_RATIO = 10.0        # SYN flood detection
UDP_PORT_SCAN = 20          # # distinct UDP dest ports in window
BLOCK_DURATION = 60         # seconds to drop offending src

class RuleBasedIDS(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.src_pktin_times = defaultdict(deque)   # src_ip -> timestamps
        self.syn_count = defaultdict(int)
        self.finrst_count = defaultdict(int)
        self.udp_ports = defaultdict(lambda: deque())  # src_ip -> deque of dst_ports
        self.last_blocked = {}
        
        # Energy monitoring for rule-based detection
        self.energy_monitor = EnergyMonitor("rule_based_detection")
        self.detection_count = 0
        self.energy_enabled = True
        self.start_time = time.time()
        self.energy_metrics = {
            "total_detections": 0,
            "total_energy": 0.0,
            "avg_cpu_percent": 0.0,
            "avg_memory_percent": 0.0,
            "detection_timestamps": []
        }

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        dp = ev.msg.datapath
        ofp = dp.ofproto; parser = dp.ofproto_parser
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)]
        self._add_flow(dp, 0, match, actions)
        self.logger.info("rule-based IDS ready (OF1.3)")

    def _add_flow(self, dp, priority, match, actions, hard_timeout=0, idle_timeout=0):
        parser = dp.ofproto_parser
        inst = [parser.OFPInstructionActions(dp.ofproto.OFPIT_APPLY_ACTIONS, actions)]
        mod = dp.ofproto_parser.OFPFlowMod(datapath=dp, priority=priority,
                                           match=match, instructions=inst,
                                           hard_timeout=hard_timeout, idle_timeout=idle_timeout)
        dp.send_msg(mod)

    def _drop_ip(self, dp, src_ip, reason=""):
        parser = dp.ofproto_parser
        match = parser.OFPMatch(ipv4_src=src_ip, eth_type=0x0800)
        self._add_flow(dp, 100, match, [], hard_timeout=BLOCK_DURATION)
        self.last_blocked[src_ip] = time.time() + BLOCK_DURATION
        self.logger.warning(f"[MITIGATION] Dropping {src_ip} for {BLOCK_DURATION}s ({reason})")

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in(self, ev):
        msg = ev.msg; dp = msg.datapath
        parser = dp.ofproto_parser; now = time.time()
        pkt = packet.Packet(msg.data)
        ip4 = pkt.get_protocol(ipv4.ipv4)
        if not ip4: return
        src, dst = ip4.src, ip4.dst

        # 1. record PacketIn times
        dq = self.src_pktin_times[src]
        dq.append(now)
        while dq and now - dq[0] > WINDOW_SEC:
            dq.popleft()

        # 2. TCP signature stats
        t = pkt.get_protocol(tcp.tcp)
        if t:
            if t.bits & 0x02: self.syn_count[src] += 1
            if (t.bits & 0x01) or (t.bits & 0x04): self.finrst_count[src] += 1

        # 3. UDP ports seen
        u = pkt.get_protocol(udp.udp)
        if u:
            q = self.udp_ports[src]
            q.append((now, u.dst_port))
            while q and now - q[0][0] > WINDOW_SEC:
                q.popleft()

        # already blocked?
        until = self.last_blocked.get(src, 0)
        if until and until > now:
            return

        # Start energy monitoring for detection
        if self.energy_enabled:
            self.energy_monitor.start_monitoring(f"detection_{self.detection_count}")
        
        detection_triggered = False
        detection_reason = ""
        
        try:
            # RULE 1: PacketIn spike
            if len(dq) >= PKTIN_SPIKE:
                self._drop_ip(dp, src, "PacketIn spike")
                detection_triggered = True
                detection_reason = "PacketIn spike"
                self.detection_count += 1
                return

            # RULE 2: SYN flood signature
            syns = self.syn_count[src]; fins = self.finrst_count[src] or 1
            if syns / float(fins) >= SYN_FIN_RATIO and syns + fins > 50:
                self._drop_ip(dp, src, "SYN/FIN ratio")
                detection_triggered = True
                detection_reason = "SYN/FIN ratio"
                self.detection_count += 1
                return

            # RULE 3: UDP port scan
            if len(set(port for _, port in self.udp_ports[src])) >= UDP_PORT_SCAN:
                self._drop_ip(dp, src, "UDP port scan")
                detection_triggered = True
                detection_reason = "UDP port scan"
                self.detection_count += 1
                return
                
        finally:
            # Stop energy monitoring and record metrics
            if self.energy_enabled:
                energy_data = self.energy_monitor.stop_monitoring()
                
                # Update energy metrics
                self.energy_metrics["total_detections"] += 1
                self.energy_metrics["total_energy"] += energy_data["emissions_kg_co2"]
                self.energy_metrics["detection_timestamps"].append(time.time())
                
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
                if self.detection_count % 10 == 0:  # Log every 10 detections
                    self.logger.info(f"[ENERGY] Rule-based detection #{self.detection_count}: "
                                   f"Energy={energy_data['emissions_kg_co2']:.6f}kg CO2, "
                                   f"CPU={energy_data['avg_cpu_percent']:.1f}%, "
                                   f"Memory={energy_data['avg_memory_percent']:.1f}%, "
                                   f"Reason={detection_reason}")
        
        # fallback: normal forwarding
        in_port = msg.match['in_port']
        actions = [parser.OFPActionOutput(dp.ofproto.OFPP_FLOOD)]
        match = parser.OFPMatch(eth_type=0x0800, ipv4_src=src)
        self._add_flow(dp, 1, match, actions, idle_timeout=10)
        out = parser.OFPPacketOut(datapath=dp, buffer_id=dp.ofproto.OFP_NO_BUFFER,
                                  in_port=in_port, actions=actions, data=msg.data)
        dp.send_msg(out)
    
    def get_energy_metrics(self):
        """Get accumulated energy metrics"""
        return {
            "total_detections": self.energy_metrics["total_detections"],
            "total_energy_kg_co2": self.energy_metrics["total_energy"],
            "avg_cpu_percent": self.energy_metrics["avg_cpu_percent"],
            "avg_memory_percent": self.energy_metrics["avg_memory_percent"],
            "energy_per_detection": (
                self.energy_metrics["total_energy"] / self.energy_metrics["total_detections"]
                if self.energy_metrics["total_detections"] > 0 else 0
            ),
            "detection_rate": (
                self.energy_metrics["total_detections"] / (time.time() - self.start_time)
                if hasattr(self, 'start_time') and self.start_time > 0 else 0
            )
        }
    
    def save_energy_metrics(self, filepath="rule_based_energy_metrics.json"):
        """Save energy metrics to file"""
        import json
        
        metrics = self.get_energy_metrics()
        metrics["timestamp"] = time.time()
        metrics["detection_history"] = self.energy_metrics["detection_timestamps"]
        
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        self.logger.info(f"[ENERGY] Saved energy metrics to {filepath}")
        return metrics

        # fallback: normal forwarding
        in_port = msg.match['in_port']
        actions = [parser.OFPActionOutput(dp.ofproto.OFPP_FLOOD)]
        match = parser.OFPMatch(eth_type=0x0800, ipv4_src=src)
        self._add_flow(dp, 1, match, actions, idle_timeout=10)
        out = parser.OFPPacketOut(datapath=dp, buffer_id=dp.ofproto.OFP_NO_BUFFER,
                                  in_port=in_port, actions=actions, data=msg.data)
        dp.send_msg(out)
