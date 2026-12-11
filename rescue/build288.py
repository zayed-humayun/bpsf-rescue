"""Build lean BP-SF records for the [[288,12,18]] code.
usage: python rescue/build288.py P SHOTS SEED PROCS"""
import sys, time
sys.path.insert(0, '.')
import lab
p, n, seed, procs = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
t = time.time()
R = lab.records("288", p, shots=n, seed=seed, procs=procs, verbose=True, lean=True)
print(f"288 p={p} shots={n} seed={seed}: {time.time()-t:.0f} s, hard {len(R.hard)}, "
      f"BP-SF failures {int(R.fail_serial.sum())}", flush=True)
