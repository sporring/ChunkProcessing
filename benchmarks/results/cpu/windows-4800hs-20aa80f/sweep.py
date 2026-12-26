from pathlib import Path
import subprocess
base=Path('target/cpu-probe')
out=base/'sweep'
out.mkdir(exist_ok=True)
s=Path('benchmarks/cpu/main.rs').read_text().replace('../../tests','../../../tests')
s=s[:s.index('    let count = expected')]+'}\n'+s[s.index('fn spatial'): ]
s=s[:s.index('    let shape = dims.map')]+ '    let x = data(5*h*w);\n'+s[s.index('    let a: Vec<_> = x.iter().map(|&v| f32'):]
s=s[:s.index('fn medians')]+s[s.index('fn main()'):]
s=s[:s.index('    linear(32')]+'''
    for w in [127,128,129,132,255,256,257,260,511,512,513,516,1023,1024,1025,1028] {
        spatial(32768/w,w,samples);
    }
    for h in [2,4,8,16,32,48,64,96,128,256,384,512,768,1024,1536,2048,4096] {
        linear(h,1024,samples);
        if h != 32 { spatial(h,1024,samples); }
    }
}
'''
(out/'main.rs').write_text(s)
for name in ['portable','native']:
 lib=next((base/name).rglob('libchunkprocessing*.rlib'))
 subprocess.run(['rustc','--edition=2021','-O','-Awarnings','--extern','chunkprocessing='+str(lib),str(out/'main.rs'),'-o',str(out/(name+'.exe'))]+(['-Ctarget-cpu=native'] if name=='native' else []),check=True)
p=Path('benchmarks/cpu/probe.py').resolve()
s=p.read_text()
s=s[:s.index('    subprocess.run(',s.index('def build'))]+'    exe = TARGET / "sweep" / (name+".exe")\n'+s[s.index('    features = {}'):]
exec(compile(s,str(p),'exec'),dict(__file__=str(p),__name__='__main__'))
