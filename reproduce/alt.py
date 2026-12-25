from pathlib import Path
import shutil
n='flash_bwd_launch_template.h'
p=Path('probe/hopper')
d=Path('lookup/hopper')
shutil.copytree(p,d,dirs_exist_ok=True,ignore=shutil.ignore_patterns('build','__pycache__','*.so'))
s=(p/n).read_text()
at='        if (trace145) std::fprintf(stderr,"GRID'
assert s.count(at)==1
s=s.replace(at,'''        if (mode("flat")) {
            ord.stripe_tiles=0; ord.batch_first=true; ord.group_k_tiles=false;
            ord.key_first=false; ord.wide_tiles=false;
        }
        if (mode("rectcmp")) { ord.packed_tiles=0; }
        if (mode("packplain")) {
            ord.batch_first=false; ord.key_first=false; ord.packed_group=1;
        }
'''+at)
(d/n).write_text(s)
