#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, "/usr/lib/python3/dist-packages")

import os, time, json, psutil, socket, shutil, subprocess, signal
from contextlib import contextmanager
from codecarbon import EmissionsTracker
from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch
from mininet.topo import Topo
from mininet.link import TCLink
from mininet.log import setLogLevel

def _ensure_root_and_mininet():
    sys_path_added = "/usr/lib/python3/dist-packages"
    if sys_path_added not in sys.path:
        sys.path.insert(0, sys_path_added)
    if os.geteuid() != 0:
        env = os.environ.copy()
        env["PYTHONPATH"] = sys_path_added + ":" + env.get("PYTHONPATH", "")
        os.execve("/usr/bin/sudo", ["sudo", "-E", sys.executable] + sys.argv, env)
_ensure_root_and_mininet()

CONTROLLER_IP  = os.environ.get("CONTROLLER_IP", "127.0.0.1")
OF_PORT        = int(os.environ.get("OF_PORT", "6653"))
RYU_APP        = os.environ.get("RYU_APP", "ryu.app.simple_switch_13")
PCAP           = os.environ.get("PCAP", "capture.pcap")
SCEN_JSON      = os.environ.get("SCEN_JSON", "scenario.json")
BENIGN_WARMUP  = int(os.environ.get("BENIGN_WARMUP", "10"))   # 10 seconds warmup for balanced dataset generation
ATTACK_DUR     = int(os.environ.get("ATTACK_DUR", "20"))      # 20 seconds attack duration for balanced dataset generation
BENIGN_COOLDN  = int(os.environ.get("BENIGN_COOLDN", "20"))    # 20 seconds cooldown for balanced dataset generation
PCAP_MAX_PKTS  = int(os.environ.get("PCAP_MAX_PKTS", "40000")) # Reduced packet limit for balanced dataset

# run HTTP on 8080 to avoid “connection refused” edge cases
HTTP_PORT      = int(os.environ.get("HTTP_PORT", "8080"))

HPING3   = "/usr/sbin/hping3"
SLOWHTTP = "/usr/bin/slowhttptest"

def _resolve_ryu_cmd():
    rb = os.environ.get("RYU_BIN")
    if rb and os.path.exists(rb): return [rb]
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        cand = os.path.join(venv, "bin", "ryu-manager")
        if os.path.exists(cand): return [cand]
    wh = shutil.which("ryu-manager")
    return [wh] if wh else [sys.executable, "-m", "ryu.cmd.manager"]
RYU_CMD_BASE = _resolve_ryu_cmd()

class TreeTopo(Topo):
    def build(self):
        # Create 5 switches in a hierarchical tree structure
        s1 = self.addSwitch('s1')  # Root switch
        s2 = self.addSwitch('s2')  # Level 1 switch 1
        s3 = self.addSwitch('s3')  # Level 1 switch 2
        s4 = self.addSwitch('s4')  # Level 2 switch 1
        s5 = self.addSwitch('s5')  # Level 2 switch 2
        
        # Create 10 hosts with IPs 10.0.0.1 to 10.0.0.10/24
        h1 = self.addHost('h1', ip='10.0.0.1/24')
        h2 = self.addHost('h2', ip='10.0.0.2/24')
        h3 = self.addHost('h3', ip='10.0.0.3/24')
        h4 = self.addHost('h4', ip='10.0.0.4/24')
        h5 = self.addHost('h5', ip='10.0.0.5/24')
        h6 = self.addHost('h6', ip='10.0.0.6/24')
        h7 = self.addHost('h7', ip='10.0.0.7/24')
        h8 = self.addHost('h8', ip='10.0.0.8/24')
        h9 = self.addHost('h9', ip='10.0.0.9/24')
        h10 = self.addHost('h10', ip='10.0.0.10/24')
        
        # Connect switches in tree topology
        self.addLink(s1, s2)  # Root to Level 1 switch 1
        self.addLink(s1, s3)  # Root to Level 1 switch 2
        self.addLink(s2, s4)  # Level 1 switch 1 to Level 2 switch 1
        self.addLink(s3, s5)  # Level 1 switch 2 to Level 2 switch 2
        
        # Connect hosts to switches (2 hosts per leaf switch)
        self.addLink(s2, h1); self.addLink(s2, h2)
        self.addLink(s3, h3); self.addLink(s3, h4)
        self.addLink(s4, h5); self.addLink(s4, h6)
        self.addLink(s5, h7); self.addLink(s5, h8)
        self.addLink(s4, h9); self.addLink(s5, h10)  # Additional hosts

def _has(path): return os.path.exists(path)
def wait_for_port(host, port, timeout=12.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host,port),timeout=0.5): return True
        except: time.sleep(0.25)
    return False

@contextmanager
def ryu_controller(apps):
    cmd = RYU_CMD_BASE + ["--ofp-tcp-listen-port", str(OF_PORT)] + [a for a in apps.split(",") if a]
    p = subprocess.Popen(cmd, stdout=open("ryu.log","w"), stderr=subprocess.STDOUT)
    if not wait_for_port("127.0.0.1", OF_PORT, 12): 
        p.terminate()
        raise RuntimeError("Ryu failed to open the OF port (see ryu.log).")
    try: yield p
    finally:
        if p and p.poll() is None:
            p.terminate()
            try: p.wait(3)
            except subprocess.TimeoutExpired: p.kill()

def build_net():
    topo = TreeTopo()
    net  = Mininet(topo=topo, controller=None, switch=OVSSwitch, link=TCLink, build=True, autoSetMacs=True)
    net.addController('c0', controller=RemoteController, ip=CONTROLLER_IP, port=OF_PORT)
    net.start()
    for s in ['s1','s2','s3','s4','s5']:
        net.get(s).cmd(f'ovs-vsctl set bridge {s} protocols=OpenFlow13')
    return net

# Capture where host traffic actually hits the switches (leaf ports)
CAP_FILTER = ["ip","and","(","tcp","or","udp","or","icmp",")","and","not","port","22"]
# Updated interfaces for 5 switches with 10 hosts
CAP_IFACES = ["s2-eth2","s2-eth3","s3-eth2","s3-eth3","s4-eth2","s4-eth3","s4-eth4","s5-eth2","s5-eth3","s5-eth4"]

def capture_start():
    os.makedirs("pcaps_tmp", exist_ok=True)
    per_iface = max(200, PCAP_MAX_PKTS // max(1,len(CAP_IFACES)))  # Reduced per-interface packet limit
    pids = []
    for iface in CAP_IFACES:
        out = os.path.join("pcaps_tmp", f"{iface}.pcap")
        cmd = ["tcpdump","-U","-n","-i",iface,"-c",str(per_iface),"-w",out] + CAP_FILTER
        p  = subprocess.Popen(cmd, stdout=open(f"/tmp/tcpdump_{iface}.log","w"), stderr=subprocess.STDOUT)
        pids.append(p.pid)
    with open("pcaps_tmp/pids.txt","w") as f:
        for pid in pids: f.write(str(pid)+"\n")
    time.sleep(1)

def capture_stop():
    try:
        with open("pcaps_tmp/pids.txt") as f:
            for line in f:
                try: os.kill(int(line.strip()), signal.SIGTERM)
                except: pass
    except FileNotFoundError:
        pass
    time.sleep(1)
    pcaps = [os.path.join("pcaps_tmp",x) for x in os.listdir("pcaps_tmp") if x.endswith(".pcap")]
    if pcaps and shutil.which("mergecap"):
        subprocess.check_call(["mergecap","-w",PCAP] + pcaps)
    elif pcaps:
        shutil.copyfile(pcaps[0], PCAP)

def start_benign(net):
    h1,h2,h3,h4,h5,h6,h7,h8,h9,h10 = (net.get(x) for x in ('h1','h2','h3','h4','h5','h6','h7','h8','h9','h10'))
    
    # HTTP servers on multiple hosts for realistic enterprise environment
    h1.cmd(f'python3 -m http.server {HTTP_PORT} >/tmp/h1_http.log 2>&1 &')
    h5.cmd(f'python3 -m http.server {HTTP_PORT+1} >/tmp/h5_http.log 2>&1 &')
    h9.cmd(f'python3 -m http.server {HTTP_PORT+2} >/tmp/h9_http.log 2>&1 &')
    time.sleep(0.4)
    
    # Test reachability
    ok = h2.cmd(f"curl -sS --max-time 2 http://10.0.0.1:{HTTP_PORT}/ >/dev/null; echo $?").strip()
    if ok != "0":
        raise RuntimeError("HTTP server on h1 not reachable from h2 (check /tmp/h1_http.log).")

    # Distributed HTTP clients across multiple hosts
    h2.cmd(f"bash -c 'while true; do curl -s --max-time 2 http://10.0.0.1:{HTTP_PORT}/ >/dev/null; sleep 2; done' >/tmp/h2_http.log 2>&1 &")
    h4.cmd(f"bash -c 'while true; do curl -s --max-time 2 http://10.0.0.1:{HTTP_PORT}/ >/dev/null; sleep 1; done' >/tmp/h4_http.log 2>&1 &")
    h6.cmd(f"bash -c 'while true; do curl -s --max-time 2 http://10.0.0.5:{HTTP_PORT+1}/ >/dev/null; sleep 3; done' >/tmp/h6_http.log 2>&1 &")
    h8.cmd(f"bash -c 'while true; do curl -s --max-time 2 http://10.0.0.9:{HTTP_PORT+2}/ >/dev/null; sleep 1; done' >/tmp/h8_http.log 2>&1 &")
    h10.cmd(f"bash -c 'while true; do curl -s --max-time 2 http://10.0.0.1:{HTTP_PORT}/ >/dev/null; sleep 2; done' >/tmp/h10_http.log 2>&1 &")

    # UDP traffic from multiple hosts to different ports
    udp_hosts_ports = [
        (h3, 5001), (h3, 5353), (h3, 7000),
        (h7, 53), (h7, 123), (h7, 5002),
        (h10, 7001), (h10, 5354)
    ]
    
    for host, port in udp_hosts_ports:
        host.cmd(f"bash -c 'while true; do echo hi | nc -u -w1 10.0.0.1 {port}; sleep 1; done' >/tmp/h{host.name}_uc_{port}.log 2>&1 &")

    # ICMP traffic between multiple host pairs
    h2.cmd("bash -c 'while true; do ping -c1 -W1 10.0.0.3 >/dev/null; sleep 2; done' >/tmp/h2_ping.log 2>&1 &")
    h3.cmd("bash -c 'while true; do ping -c1 -W1 10.0.0.5 >/dev/null; sleep 3; done' >/tmp/h3_ping.log 2>&1 &")
    h4.cmd("bash -c 'while true; do ping -c1 -W1 10.0.0.7 >/dev/null; sleep 2; done' >/tmp/h4_ping.log 2>&1 &")
    h6.cmd("bash -c 'while true; do ping -c1 -W1 10.0.0.9 >/dev/null; sleep 4; done' >/tmp/h6_ping.log 2>&1 &")
    h8.cmd("bash -c 'while true; do ping -c1 -W1 10.0.0.2 >/dev/null; sleep 3; done' >/tmp/h8_ping.log 2>&1 &")

def _burst_syn(net, target, secs, host='h2'):
    if not _has(HPING3): return None
    st = time.time()
    # Use rate limiting instead of flood for more realistic attacks
    net.get(host).cmd(f"{HPING3} -S {target} -p {HTTP_PORT} -i u10000 >/tmp/{host}_syn.log 2>&1 &")
    time.sleep(secs)
    net.get(host).cmd(f"pkill -f 'hping3 -S {target}' || true")
    return (st, time.time(), "syn_flood")

def _burst_udp(net, target, port, secs, host='h3'):
    if not _has(HPING3): return None
    st = time.time()
    # Use rate limiting instead of flood for more realistic attacks
    net.get(host).cmd(f"{HPING3} --udp {target} -p {port} -i u10000 >/tmp/{host}_udp.log 2>&1 &")
    time.sleep(secs)
    net.get(host).cmd(f"pkill -f 'hping3 --udp {target}' || true")
    return (st, time.time(), f"udp_flood_p{port}")

def _burst_slowloris(net, target, secs, host='h4'):
    if not _has(SLOWHTTP): return None
    st = time.time()
    # Reduced intensity for more realistic attacks
    net.get(host).cmd(f"{SLOWHTTP} -c 200 -H -i 20 -r 50 -t {max(secs,15)} -u http://{target}:{HTTP_PORT}/ >/tmp/{host}_slowloris.log 2>&1 &")
    time.sleep(secs)
    net.get(host).cmd("pkill -f slowhttptest || true")
    return (st, time.time(), "slowloris")

def run_attacks_balanced(net, target="10.0.0.1", total_secs=ATTACK_DUR):
    # Attack pattern for balanced dataset generation - shorter attacks with cooldown
    # 3 attacks with shorter durations to generate ~700 flows like dataset_balanced.csv
    attack_plan = [
        ("h2", "syn", 5),        # SYN flood: 5 seconds (10-15)
        ("h3", "udp53", 5),      # UDP flood: 5 seconds (25-30)
        ("h4", "slowloris", 5),  # Slowloris: 5 seconds (40-45)
    ]
    
    windows = []
    for host, kind, secs in attack_plan:
        if secs <= 0: continue
        w = None
        if kind == "syn":
            w = _burst_syn(net, target, secs, host)
        elif kind == "udp53":
            w = _burst_udp(net, target, 53, secs, host)
        elif kind == "udp123":
            w = _burst_udp(net, target, 123, secs, host)
        elif kind == "slowloris":
            w = _burst_slowloris(net, target, secs, host)
        
        if w:
            windows.append({"start": w[0], "end": w[1], "type": w[2], "target": target, "host": host})
    
    return windows

def cleanup(net):
    for h in ['h1','h2','h3','h4','h5','h6','h7','h8','h9','h10']:
        net.get(h).cmd("pkill -9 hping3 slowhttptest python3 curl nc ping || true")

def main():
    setLogLevel('warning'); subprocess.call(["mn","-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tracker = EmissionsTracker(output_dir=".", project_name=os.path.basename(RYU_APP)); tracker.start()
    cpu_before = psutil.cpu_percent(None); mem_before = psutil.virtual_memory().percent
    attack_windows = []
    try:
        with ryu_controller(RYU_APP):
            net = build_net(); print(f"[info] Initial ping loss: {net.pingAll()}%")
            capture_start(); start_benign(net)
            time.sleep(BENIGN_WARMUP)
            attack_windows = run_attacks_balanced(net, "10.0.0.1", ATTACK_DUR)
            time.sleep(BENIGN_COOLDN)
            capture_stop(); cleanup(net); net.stop()
    finally:
        emissions = tracker.stop() or 0.0
        cpu_after = psutil.cpu_percent(None); mem_after = psutil.virtual_memory().percent
        scenario = {"attack_windows": attack_windows, "energy_kgco2": emissions,
                    "cpu_before": cpu_before, "cpu_after": cpu_after,
                    "mem_before": mem_before, "mem_after": mem_after,
                    "phases": {"benign_warmup_s": BENIGN_WARMUP,
                               "attack_total_s": ATTACK_DUR,
                               "benign_cooldown_s": BENIGN_COOLDN},
                    "pcap_max_pkts": PCAP_MAX_PKTS,
                    "pcap_filter": " ".join(CAP_FILTER)}
        with open(SCEN_JSON,"w") as f: json.dump(scenario, f, indent=2)
        print(f"[done] PCAP:{PCAP}  Scenario:{SCEN_JSON}  CO2(kg):{emissions}")

if __name__=="__main__": main()
