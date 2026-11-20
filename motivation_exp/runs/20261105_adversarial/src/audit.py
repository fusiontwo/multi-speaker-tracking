import subprocess,json,hashlib,platform,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];B=R.parents[1]
commands={'date':['date','-Is'],'uname':['uname','-a'],'cpu':['lscpu'],'memory':['free','-b'],'gpu':['nvidia-smi'],'alsa_playback':['aplay','-l'],'alsa_capture':['arecord','-l'],'usb_topology':['lsusb','-t'],'disk':['df','-h',str(R)],'mixer':['amixer','-c','UMA16v2','contents'],'git_head':['git','rev-parse','HEAD'],'git_project_status':['git','status','--short','--',str(B)],'pipewire':['wpctl','status']}
out={}
for k,c in commands.items():
 p=subprocess.run(c,text=True,capture_output=True);out[k]={'command':c,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
out['alsa_streams']={str(p):p.read_text() for p in Path('/proc/asound').glob('card*/stream0')}
out['legacy_reports_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (B/'reports').glob('*.md')}
out['time_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
(R/'results/audit/environment.json').write_text(json.dumps(out,indent=2))
geometry={'status':'nominal_user_reported_not_measured','radius_m':.30,'step_degrees':36,'theta0_physical':None,'board_orientation':None,'microphone_coordinates':None,'room_dimensions':None,'room_reverberation':None,'obstacles':None,'gain_interpretation':'USB capture attenuation exposed; analog pre-ADC gain not established','speakers':[{'speaker':i,'nominal_angle_deg':i*36,'nominal_radius_m':.30,'measured_angle':None,'measured_acoustic_center_xyz_m':None,'height_m':None,'front_surface_distance_m':None,'points_to_center':None,'usb_device':None,'spl_db':None} for i in range(10)]}
(R/'data/geometry.json').write_text(json.dumps(geometry,indent=2))
print('Audit captured; all unmeasured geometry fields remain null')
