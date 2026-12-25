import json
def C(name,s,h,g,left,right=0,b=1,k=None,dtype='bf16'):
    q=s if isinstance(s,list) else [s]*b
    return dict(name=name,q=q,k=k or q,h=h,g=g,w=[left,right],packed=isinstance(s,list),dtype=dtype)
from pathlib import Path
training=json.loads(Path(__file__).with_name('training.json').read_text())
replay=[C(f"r{s}_{l}",s,h,1,l) for s,h,widths in [(640,8,[384,448,512,576]),(896,6,[640,704,768,832]),(1024,5,[768,832]),(2560,2,[2496,2497])]for l in widths]
extra=[C('mha4k',4096,4,4,1024),C('mha8k',8192,8,8,4096),C('mha8kb',8192,4,4,4096,b=2),C('mha16k',16384,4,4,6144),
       C('gqa4k',4096,16,2,1024),C('gqa2k',2048,4,1,512), C('gqa2kb',2048,4,1,512,b=2),C('gqa8k',8192,16,2,512),
       C('f2',1024,4,2,512),C('f3',2048,6,2,512),C('f4',1024,2,1,256),C('f5',1153,2,1,64,1,b=2),
       C('raw1',1153,3,3,128,128),C('raw2',1281,3,3,256,63,b=2),C('raw3',1024,2,1,129,1),C('raw4',768,4,2,64,1),
       C('stripeA',3200,4,2,129,255),C('stripeB',2177,1,1,512),C('stripeC',4096,2,1,384),
       C('pack1',[273,0,765],8,1,256,64,k=[320,63,641]),C('pack2',[129]*15+[2048],8,2,512),
       C('pack3',[127]*31+[4097],12,2,512,64),C('pack4',[880]*3,9,1,256,64),C('pack5',[1024]*8,16,2,512),
       C('pack6',[193,0,995],8,2,173,67),C('pack7',[64]*8+[512],6,2,256,64),C('pack8',[127]*96,10,1,23,8),
       C('pack9',[128,511,2049,4096],16,2,1024),C('pack10',[1600]*5,12,2,512),
       C('ragged',1031,6,1,257,127),C('asymfp',[405,0,871],8,2,207,49,k=[309,0,941],dtype='fp16'),
       C('mha_fp',1965,4,4,603,dtype='fp16'),C('mha1',97,8,8,48,1),C('narrow',513,32,1,128)]
allcases={x['name']:x for x in training+replay+extra}
border=[C(f'guard{h}_{s}_{l}',s,h,1,l) for h,s in [(4,1280),(5,1024),(6,896),(7,768),(8,640),(9,640),(10,512),(12,512),(13,384),(16,384),(20,256)]for l in (s-192,s-65) if l>128]
border+=[C(f'guard2_{s}_{l}',s,2,1,l) for s in [2304,2432,2560,2688,2816] for l in (s-128,s-64,s-63)]
allcases.update({x['name']:x for x in border})
