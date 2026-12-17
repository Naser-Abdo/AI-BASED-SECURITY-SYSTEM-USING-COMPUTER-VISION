"""Diagnostic: shows what the activity detector measures (run with the live system stopped)."""
import time, sys
from camera import Camera
from activity_module import ActivityMonitor
cam, am = Camera(), ActivityMonitor(); time.sleep(2)
t0, n, peak = time.time(), 0, {}
while time.time() - t0 < float(sys.argv[1] if len(sys.argv) > 1 else 30):
    ev = am.update(cam.read(), time.time()); n += 1
    d = am.debug
    for k, v in d.get("speeds", {}).items(): peak[k] = max(peak.get(k, 0), v)
    print(f"t={time.time()-t0:4.1f} persons={d.get('n',0)} close={d.get('close')} speeds={d.get('speeds')} events={ev}", flush=True)
cam.close()
print(f"updates/s: {n/(time.time()-t0):.1f} | peak arm speed per person (threshold {2.2}): {peak}")
