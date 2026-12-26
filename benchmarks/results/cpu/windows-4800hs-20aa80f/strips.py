from pathlib import Path
import subprocess
base=Path('target/cpu-probe')
out=base/'strips'
out.mkdir(exist_ok=True)
s=Path('benchmarks/cpu/main.rs').read_text().replace('../../tests','../../../tests')
s=s[:s.index('    let count = expected')]+'}\n'+s[s.index('fn spatial'): ]
s=s[:s.index('    let shape = dims.map')]+ '    let x = data(5*h*w);\n'+s[s.index('    let a: Vec<_> = x.iter().map(|&v| f32'):]
s=s[:s.index('fn medians')]+s[s.index('fn main()'):]
s=s[:s.index('    measure("axis_fma_f32"')]+'''
    for rows in [4096,2,4,8,16,32,64,128,256,512,1024,2048] {
        let n=rows*w;
        measure(&format!("x_rows_{rows}"), [1,h,w],0,samples,&oracle,|d| {
            for (p,q) in center[0].chunks_exact(n).zip(d.chunks_exact_mut(n)) {
                let owner=[p];
                let v=PlaneWindow::new([1,rows,w],0,&owner).unwrap();
                chunkprocessing::convolve_axis_plane_into(black_box(v),0,chunkprocessing::Axis::X,black_box(&taps),q).unwrap();
            }
        });
    }
}
'''+s[s.index('fn main()'):]
s=s[:s.index('    linear(32')]+'''
    spatial(4096,1024,samples);
}
'''
(out/'main.rs').write_text(s)
for name in ['native']:
 lib=next((base/name).rglob('libchunkprocessing*.rlib'))
 subprocess.run(['rustc','--edition=2021','-O','-Awarnings','--extern','chunkprocessing='+str(lib),str(out/'main.rs'),'-o',str(out/(name+'.exe'))]+(['-Ctarget-cpu=native'] if name=='native' else []),check=True)
p=Path('benchmarks/cpu/probe.py').resolve()
s=p.read_text()
s=s.replace('profiles = ["portable"] if args.portable_only else ["portable", "native"]','profiles = ["portable"]')
s=s[:s.index('    subprocess.run(',s.index('def build'))]+'    exe = TARGET / "strips" / "native.exe"\n'+s[s.index('    features = {}'):]
s=s.replace('tuning = [] if name == "portable" else', 'tuning =')
exec(compile(s,str(p),'exec'),dict(__file__=str(p),__name__='__main__'))
