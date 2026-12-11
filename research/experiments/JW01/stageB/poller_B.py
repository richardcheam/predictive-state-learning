"""Supervision poller (runs on the Mac). Completion is detected from numeric markers computed on the instance (never from the echoed command text).
Exits when both blocks are DONE, on a failed block, or at the deadline; copies partial results every 30 minutes. Usage: poller_B.py DEADLINE_EPOCH LOCALDIR MAXMIN"""
import subprocess, sys, time, re, os
deadline = float(sys.argv[1]); local = sys.argv[2]; maxmin = float(sys.argv[3]); os.makedirs(local, exist_ok=True)
t_start = time.time(); last_copy = 0; last_prog = time.time(); last_n = -1
CMD = "cd /home/ubuntu/jw; echo N1=$(ls outB/b1_ep*.npz 2>/dev/null | wc -l) N2=$(ls outB/b2_ep*.npz 2>/dev/null | wc -l) D1=$(ls outB/DONE_b1 2>/dev/null | wc -l) D2=$(ls outB/DONE_b2 2>/dev/null | wc -l) X1=$(cat outB/EXIT_b1 2>/dev/null || echo -) X2=$(cat outB/EXIT_b2 2>/dev/null || echo -); exit\n"
def poll():
    r = subprocess.run(["tnr", "connect", "0"], input=CMD, capture_output=True, text=True, timeout=120).stdout.replace("\r", "")
    m = re.findall(r"N1=(\d+) N2=(\d+) D1=(\d) D2=(\d) X1=(\S+) X2=(\S+)", r)
    return m[-1] if m else None
while True:
    now = time.time()
    try: st = poll()
    except Exception as e: st = None; print("poll error", repr(e)[:100], flush=True)
    print(time.strftime("%H:%M:%S"), st, flush=True)
    if st:
        n1, n2, d1, d2, x1, x2 = st
        if int(n1) + int(n2) != last_n: last_n = int(n1) + int(n2); last_prog = now
        if now - last_prog > 1500: print('STALL (no new episode for 25 min)', st, flush=True); break
        if d1 == "1" and d2 == "1": print("ALL_DONE", st, flush=True); break
        if (d1 == "1" and x1 != "0") or (d2 == "1" and x2 != "0"): print("BLOCK_FAILED", st, flush=True); break
    if now > deadline: print("DEADLINE", st, flush=True); break
    if (now - t_start) / 60 > maxmin: print("MAXMIN", st, flush=True); break
    if now - last_copy > 1800:
        subprocess.run(["tnr", "scp", "0:/home/ubuntu/jw/outB", local], stdin=subprocess.DEVNULL, capture_output=True, timeout=600); last_copy = now
    time.sleep(60)
