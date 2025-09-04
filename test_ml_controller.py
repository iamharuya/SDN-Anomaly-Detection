#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for ML-based controller with updated 5-switch, 10-host topology
"""
import sys
import os

# Add the experiments directory to Python path to import TreeTopo
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'experiments'))

from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch
from mininet.topo import Topo
from mininet.link import TCLink
from mininet.log import setLogLevel
import time

# Import the TreeTopo class from experiments/run_experiment.py
from run_experiment import TreeTopo

def test_ml_controller():
    """Test ML-based controller with 5-switch, 10-host topology"""
    
    print("[INFO] Starting ML-based controller test with 5-switch, 10-host topology")
    
    # Create the updated topology
    topo = TreeTopo()
    net = Mininet(topo=topo, controller=None, switch=OVSSwitch, link=TCLink, 
                  build=True, autoSetMacs=True)
    
    # Add Ryu controller
    controller_ip = "127.0.0.1"
    controller_port = 6653
    net.addController('c0', controller=RemoteController, 
                     ip=controller_ip, port=controller_port)
    
    # Start the network
    net.start()
    
    # Set OpenFlow13 protocol on all switches
    for s in ['s1','s2','s3','s4','s5']:
        net.get(s).cmd(f'ovs-vsctl set bridge {s} protocols=OpenFlow13')
    
    print(f"[INFO] Network started with {len(net.switches)} switches and {len(net.hosts)} hosts")
    print(f"[INFO] Switches: {', '.join([s.name for s in net.switches])}")
    print(f"[INFO] Hosts: {', '.join([h.name for h in net.hosts])}")
    
    # Test basic connectivity
    print("\n[INFO] Testing basic connectivity...")
    loss = net.pingAll()
    print(f"[INFO] Initial ping loss: {loss}%")
    
    # Test specific host connectivity
    print("\n[INFO] Testing specific host connectivity...")
    h1 = net.get('h1')
    h3 = net.get('h3')
    h5 = net.get('h5')
    h7 = net.get('h7')
    h10 = net.get('h10')
    
    # Test connectivity between different switches
    result1 = h1.cmd('ping -c 3 -W 1 10.0.0.3')  # h1 (s2) to h3 (s3)
    result2 = h3.cmd('ping -c 3 -W 1 10.0.0.5')  # h3 (s3) to h5 (s4)
    result3 = h5.cmd('ping -c 3 -W 1 10.0.0.7')  # h5 (s4) to h7 (s5)
    result4 = h7.cmd('ping -c 3 -W 1 10.0.0.10') # h7 (s5) to h10 (s5)
    
    print(f"[INFO] h1 to h3 connectivity test:")
    print(result1)
    print(f"[INFO] h3 to h5 connectivity test:")
    print(result2)
    print(f"[INFO] h5 to h7 connectivity test:")
    print(result3)
    print(f"[INFO] h7 to h10 connectivity test:")
    print(result4)
    
    # Wait for controller to establish connections
    print("\n[INFO] Waiting for controller connections...")
    time.sleep(3)
    
    # Check switch connections to controller
    print("\n[INFO] Checking switch-controller connections...")
    for switch in net.switches:
        try:
            result = switch.cmd('ovs-ofctl dump-ports-desc')
            print(f"[INFO] {switch.name} ports:")
            print(result)
        except Exception as e:
            print(f"[ERROR] Failed to get port info from {switch.name}: {e}")
    
    # Keep the network running for manual testing
    print("\n[INFO] Network is ready for testing!")
    print("[INFO] You can now test the ML-based controller with commands like:")
    print("  h2 hping3 -S 10.0.0.1 -p 80 -i u1000 -c 50")
    print("  tail -f ryu.log | grep -E '(ML BLOCKED|drop_src_ip)'")
    print("  sudo ovs-ofctl dump-flows s1")
    print("\n[INFO] Type 'exit' or press Ctrl+C to stop the network")
    
    try:
        # Keep the network running
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[INFO] Stopping network...")
        net.stop()
        print("[INFO] Network stopped")

if __name__ == "__main__":
    setLogLevel('info')
    test_ml_controller()