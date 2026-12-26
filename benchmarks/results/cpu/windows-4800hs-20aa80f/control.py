from pathlib import Path
p=Path('benchmarks/cpu/probe.py').resolve()
s=p.read_text().replace('[] if name == "portable" else ["-Ctarget-cpu=native"]','["-Ctarget-feature=+avx2," + ("-fma" if name == "portable" else "+fma")]').replace('target = TARGET / name','target = TARGET / "avx2-control" / name').replace('join(tuning),','join(tuning + ["--emit=asm,link"]),')
exec(compile(s,str(p),'exec'),dict(__file__=str(p),__name__='__main__'))
