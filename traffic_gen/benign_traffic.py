# Launch D-ITG benign flows inside Mininet hosts via host.cmd from orchestrator; this module just holds plan
BENIGN_PLAN = [
  # (src, dst, proto, seconds, extra ITGSend args)
  ("h2","h1","TCP",60,""),   # web-like
  ("h3","h1","UDP",60,""),   # DNS-like
  ("h4","h1","TCP",60,""),   # misc client
  ("h5","h1","TCP",60,""),   # web-like
  ("h6","h1","UDP",60,""),   # DNS-like
  ("h7","h1","TCP",60,""),   # misc client
  ("h8","h5","TCP",60,""),   # inter-server
  ("h9","h1","UDP",60,""),   # DNS-like
  ("h10","h1","TCP",60,""),  # misc client
]
