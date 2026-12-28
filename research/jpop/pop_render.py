"""Render the original pop study with a fixed arrangement and a supplied melody."""
import ctypes as C
import numpy as np
import wave, random, subprocess, pathlib, struct
from pop_seed import CHORDS

def render_song(mel, output, soundfont, bpm=112, phrase_shape=False):
    rng=random.Random(245)
    sr=44100
    spb=60/bpm
    N=len(CHORDS)
    chords=CHORDS
    melrng=random.Random(245)
    # melodic pitches are intentionally fixed for this listening study.
    events=[]
    notes=[]
    def note(ch,p,b,d,v,j=.005):
        assert 0<=p<=127 and 0<d and b>=0 and b+d<=N*4+.1
        shift = (melrng if ch in (0,5) else rng).uniform(-j,j)
        s=max(0,int((b*spb+shift)*sr))
        e=max(s+1,int(((b+d)*spb+shift)*sr))
        v=max(1,min(127,int(v)))
        events.extend([(s,1,ch,p,v),(e,0,ch,p,0)])
        notes.append((ch,p,b,d,v))
    def drum(p,b,v,d=.075):
        note(9,p,b,d,v,.002)
    for i,(name,root,voicing) in enumerate(chords):
        t=i*4
        chorus=16<=i<31
        pre=8<=i<16
        ending=i==31
        for k,(p,b,d) in enumerate(mel[i]):
            v=(86 if i<8 else 90 if pre else 100)- (3 if k>0 else 0)+melrng.randint(-3,3)
            if i==31:v=80
            gate=.97
            if phrase_shape:
                # Shaped accent and articulation are authored performance choices.
                # Phrase apex and direction matter, not per-bar identical stress.
                phase=(i%4*4+b)/16
                curve=1-abs(phase-.6)/.6
                v+=round(6*curve)+(3 if d>=1.25 else 0)
                if k and p>mel[i][k-1][0]:v+=2
                if k==len(mel[i])-1 and i%4==3:v-=7;gate=.91
                elif d<.55:gate=.91;v-=3
                else:gate=.985
            # Felt-like piano melody; phrases leave real breathing spaces.
            note(0,p,t+b,d*gate,v,.008)
            if chorus and (d>=.75 or k==0):
                note(5,p,t+b+.013,max(.08,d*.89),v-42,.006)
        # Compact voice-leading via harmonic inversion; bass carries root motion.
        if ending:
            note(1,root,t,3.72,63)
            for p in voicing:note(2,p,t,3.65,58)
            for p in voicing[1:]:note(4,p+12,t,3.50,43)
            drum(36,t,75)
            drum(49,t,57,.45)
            continue
        # Bass; controlled rhythmic lift, fifth or octave from the chord.
        if chorus:
            seq=[(0,0,.83,83),(1,12,.44,72),(1.5,0,.43,77),(2,0,.75,80),(3,12,.43,72),(3.5,0,.40,69)]
        elif pre:
            seq=[(0,0,.91,74),(1.5,12,.43,64),(2,0,1.35,72),(3.5,12,.39,62)]
        else:
            seq=[(0,0,1.45,70),(1.5,12,.4,60),(2,0,1.45,69)]
        for b,p,d,v in seq:note(1,root+p,t+b,d,v)
        # EP comping, intentionally different rhythm across sections.
        comp=[(0,1.35,53),(2,1.4,48)] if i<8 else [(0,1.3,58),(1.5,.39,44),(2.5,1.08,53)] if pre else [(0,1.1,61),(1.5,.36,52),(2.5,1.10,57)]
        for b,d,v in comp:
            for n,p in enumerate(voicing):
                note(2,p,t+b+n*.011,d-.035,v-rng.randint(0,5),.004)
        # Clean rhythmic guitars; avoid a constant mechanical stream.
        if i<8:
            patt=[(.5,0),(1,2),(1.5,3),(2.5,1),(3,2)]
            for b,n in patt:note(3,voicing[n]+12,t+b,.39,48+rng.randint(-4,4))
        else:
            for b in ([.5,1.5,2.5,3.5] if chorus else [.5,2.5,3.5]):
                for n,p in enumerate(voicing[1:]):
                    note(3,p+12,t+b+n*.010,.19,50+(5 if chorus else 0)-n*3)
        if pre or chorus:
            for p in voicing[1:]:note(4,p+12,t,3.82,39+(6 if chorus else 0))
        # Light drum kit: backbeat, accented subdivisions, kick drives arrangement.
        if i<2: continue
        for b in range(8):
            drum(42,t+b*.5,(45 if b%2==0 else 33)+(7 if chorus else 0)+rng.randint(-3,3))
        drum(36,t,76+(11 if chorus else 0))
        drum(36,t+2,71+(9 if chorus else 0))
        if chorus or pre:drum(36,t+2.75,70)
        if chorus:drum(36,t+3.5,62)
        drum(38,t+1,72+(8 if chorus else 0));drum(38,t+3,76+(8 if chorus else 0))
        if chorus and i in (16,24):drum(49,t,73,.65)
        if i in (7,15,23,30):
            drum(45,t+3.5,60);drum(47,t+3.75,68)
    # MIDI output suitable for auditing. Tempo, programs, notes, independent channels.
    def vlq(n):
        arr=[n&127];n>>=7
        while n:arr.insert(0,(n&127)|128);n>>=7
        return bytes(arr)
    PPQ=480
    m_events=[(0,0,b'\xff\x51\x03'+round(60e6/bpm).to_bytes(3,'big')), (0,0,b'\xff\x58\x04\x04\x02\x18\x08')]
    programs={0:0,1:33,2:4,3:27,4:48,5:25}
    vols={0:113,1:98,2:76,3:64,4:59,5:68,9:82}
    pans={0:64,1:64,2:52,3:89,4:74,5:40,9:64}
    for ch in vols:
        if ch!=9:m_events.append((0,0,bytes([0xc0|ch,programs[ch]])))
        m_events.extend([(0,0,bytes([0xb0|ch,7,vols[ch]])),(0,0,bytes([0xb0|ch,10,pans[ch]]))])
    for s,on,ch,p,v in events:
        tick=round(s/sr/spb*PPQ)
        m_events.append((tick,2 if on else 1,bytes([ (0x90 if on else 0x80)|ch,p,v])))
    data=b'';last=0
    for tick,order,payload in sorted(m_events,key=lambda x:(x[0],x[1])):
        data+=vlq(tick-last)+payload;last=tick
    data+=vlq(0)+b'\xff\x2f\x00'
    pathlib.Path(str(output)+'.mid').write_bytes(b'MThd'+struct.pack('>IHHH',6,0,1,PPQ)+b'MTrk'+struct.pack('>I',len(data))+data)
    # Render sampled instruments directly through system FluidSynth.
    L=C.CDLL('libfluidsynth.so.3')
    def sig(name, rest, args):
        f=getattr(L,name);f.restype=rest;f.argtypes=args;return f
    P=C.c_void_p;I=C.c_int;D=C.c_double;S=C.c_char_p
    settings=sig('new_fluid_settings',P,[])()
    sig('fluid_settings_setnum',I,[P,S,D])(settings,b'synth.sample-rate',sr)
    sig('fluid_settings_setnum',I,[P,S,D])(settings,b'synth.gain',.65)
    syn=sig('new_fluid_synth',P,[P])(settings)
    sf=sig('fluid_synth_sfload',I,[P,S,I])(syn,str(soundfont).encode(),1)
    assert sf>=0
    program=sig('fluid_synth_program_change',I,[P,I,I])
    cc=sig('fluid_synth_cc',I,[P,I,I,I])
    for ch in vols:
        if ch!=9:program(syn,ch,programs[ch])
        cc(syn,ch,7,vols[ch]);cc(syn,ch,10,pans[ch]);cc(syn,ch,91, (32 if ch==0 else 22 if ch!=9 else 9))
    onfn=sig('fluid_synth_noteon',I,[P,I,I,I]);offfn=sig('fluid_synth_noteoff',I,[P,I,I])
    write=sig('fluid_synth_write_float',I,[P,I,P,I,I,P,I,I])
    events.sort()
    total=int((N*4*spb+2.2)*sr)
    stereo=np.zeros((total,2),np.float32)
    last=0
    def render(end):
        nonlocal last
        if end>last:
            ptr=stereo.ctypes.data+last*8
            assert write(syn,end-last,ptr,0,2,ptr,1,2)==0
            last=end
    for s,on,ch,p,v in events:
        render(s)
        (onfn(syn,ch,p,v) if on else offfn(syn,ch,p))
    render(total)
    peak=float(np.max(np.abs(stereo)))
    rms=float(np.sqrt(np.mean(stereo**2)))
    print('pre peak,rms',peak,rms,'notes',len(notes),'duration',total/sr)
    assert .01<peak<5 and np.all(np.isfinite(stereo))
    # Gentle mastering and tail fade.
    stereo*=min(.89/peak,3.0)
    stereo[-sr:]*=np.linspace(1,0,sr,dtype=np.float32)[:,None]
    with wave.open(str(output)+'.wav','wb') as w:
        w.setnchannels(2);w.setsampwidth(2);w.setframerate(sr)
        w.writeframes(np.clip(stereo*32767,-32767,32767).astype('<i2').tobytes())
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(output)+'.wav','-codec:a','libmp3lame','-b:a','192k',str(output)+'.mp3'],check=True)
