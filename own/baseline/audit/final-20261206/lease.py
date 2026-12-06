"""Read the monotonic cutoff of the current protected worker."""
import os
import subprocess

def lease_end():
    worker=os.environ['BASELINE_WORKER_UNIT']+'.service'
    path=subprocess.check_output(['busctl','--user','call','org.freedesktop.systemd1','/org/freedesktop/systemd1','org.freedesktop.systemd1.Manager','GetUnit','s',worker],text=True).split('"')[1]
    def us(interface,name):
        return int(subprocess.check_output(['busctl','--user','get-property','org.freedesktop.systemd1',path,'org.freedesktop.systemd1.'+interface,name],text=True).split()[-1])
    return (us('Unit','ActiveEnterTimestampMonotonic')+us('Service','RuntimeMaxUSec'))/1e6


def room_for_checkpoint(folder,bytes_needed):
    st=os.statvfs(folder)
    return st.f_bavail*st.f_frsize-bytes_needed>=43_500_000_000
