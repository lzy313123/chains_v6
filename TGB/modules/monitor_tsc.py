#!/usr/bin/env python3
import os, sys, subprocess
from datetime import datetime

LOG_FILE = "/root/autodl-tmp/supply-chains-improved/logs/tsc_experiment_20260713_114438.log"

def get_gpu():
    try:
        r = subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,memory.total","--format=csv,noheader"],capture_output=True,text=True,timeout=5)
        p = r.stdout.strip().split(", ")
        return f"GPU {p[0]} | Mem {p[1]}/{p[2]}"
    except:
        return "GPU N/A"

def alive():
    try:
        r = subprocess.run(["ps","aux"],capture_output=True,text=True,timeout=5)
        o = r.stdout
        if "model_experiments_tsc" in o or "run_experiment" in o: return True
        return any("nohup" in l and "python" in l for l in o.split("\n"))
    except:
        return True

def show():
    if not os.path.exists(LOG_FILE): print("Log not found"); return
    with open(LOG_FILE,"r") as f: lines = f.readlines()
    
    run, epoch, loss, vmrr, vrmse = 0, 0, None, None, None
    for l in lines:
        s = l.strip()
        if ">>> Run:" in s:
            try: run = int(s.split("Run:")[1].split("<<")[0])
            except: pass
        if "Epoch:" in s:
            for p in s.split(","):
                p = p.strip()
                if p.startswith("Epoch:"):
                    try: epoch = int(p.split(":")[1])
                    except: pass
                if p.startswith("loss:"): loss = p.split(":")[1].strip()
        if "Validation mrr:" in s:
            try:
                vmrr = s.split("Validation mrr:")[1].split(",")[0].strip()
                vrmse = s.split("RMSE:")[1].strip()
            except: pass
    
    is_alive = alive()
    if not is_alive:
        status = "DONE" if epoch >= 100 else "STOPPED"
    else:
        status = "RUNNING" if epoch > 0 else "starting..."
    
    progress = ""
    for l in reversed(lines[-3:]):
        if "%|" in l and "/" in l:
            progress = l.strip()[:70]
            break
    
    print("=" * 55)
    print(f" TSC Monitor @ {datetime.now().strftime('%H:%M:%S')}")
    print(f" Status: {status}")
    print(f" Run: {run+1}/3 | Epoch: {epoch}/100")
    if loss: print(f" Loss: {loss}")
    if vmrr: print(f" Val MRR: {vmrr} | RMSE: {vrmse}")
    if progress: print(f" {progress}")
    print(f" {get_gpu()}")
    print(f" Log: {len(lines)} lines, {os.path.getsize(LOG_FILE)//1024} KB")
    print("-" * 55)
    for l in reversed(lines[-8:]):
        s = l.strip()
        if s and any(x in s for x in ["Epoch:","Validation","Test",">>>","save","INFO"]):
            print(f" {s[:110]}")
    print("=" * 55)

if __name__ == "__main__":
    if len(sys.argv) > 1: LOG_FILE = sys.argv[1]
    show()
