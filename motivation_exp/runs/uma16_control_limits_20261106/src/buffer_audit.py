"""Bounded native capture buffering tests. No speaker playback."""
import subprocess
from control_audit import R, protected, unity, dump, read_control, cmd
import soundfile as sf

out=R/'results/buffering'
out.mkdir(exist_ok=False)
with protected('buffering') as card:
    unity(card)
    # `--` avoids misinterpreting a negative control value as a CLI option.
    p=cmd(['amixer','-c',card,'--','cset','name=Mic Capture Volume,index=1','-1'])
    boundary=dict(requested_raw=-1,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,
                  observed=read_control(card,'name=Mic Capture Volume,index=1'))
    unity(card)
    rows=[]
    for period,buffer in [(16,64),(32,128),(80,320),(160,640)]:
        wav=out/f'period{period}_buffer{buffer}.wav'
        args=['arecord','-D',f'hw:{card},0','-r','16000','-c','16','-f','S32_LE','-s','16000',
              '--fatal-errors','--dump-hw-params','-v',f'--period-size={period}',f'--buffer-size={buffer}',str(wav)]
        p=subprocess.run(args,capture_output=True,text=True,timeout=5)
        (out/f'period{period}_buffer{buffer}.log').write_text(p.stdout+p.stderr)
        row=dict(period_requested_frames=period,buffer_requested_frames=buffer,command=args,
                 returncode=p.returncode,stderr=p.stderr)
        if wav.exists():
            info=sf.info(wav);row.update(frames=info.frames,channels=info.channels,sample_rate=info.samplerate)
        rows.append(row)
    dump(out/'results.json',dict(lower_boundary=boundary,rows=rows,
         scope='One-second probes of host ALSA buffering. Not analog sensitivity and not a minimum stable long-duration latency certification.'))
    print([(r['period_requested_frames'],r['returncode'],r.get('frames')) for r in rows],flush=True)
