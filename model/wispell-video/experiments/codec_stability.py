import torch as t,json,random,statistics
from pathlib import Path
import trial as s
root=Path('../learned-av-cross10-sttd20')
args=json.load(open(root/'args.json'))
m=Path(args[args.index('--image')+1])
rows=json.load(open(m))['train']
ix=[0]+random.Random(341).sample(range(1,len(rows)),127)
t.set_num_threads(1)
t.backends.mha.set_fastpath_enabled(False)
t.cuda.set_per_process_memory_fraction(.14)
t.manual_seed(1981)
net=s.LearnedMedia().cuda().eval()
net.visual.decoder.channels_last_repair=True
@t.inference_mode()
def probe():
 data=[]
 for i in ix:
    row=rows[i]
    x,_=s.visual_input(dict(row,file=str(m.parent/row['file'])) ,192,'cuda')
    data.append(x)
 scores=[]
 for step in (0,384):
    if step:
        ck=t.load(root/'run/checkpoint.pt',mmap=True,map_location='cpu',weights_only=True)
        assert ck['step']==step
        net.load_state_dict(ck['model'])
    def measure(x):
        with t.autocast('cuda',t.bfloat16):
            v=net.visual
            y=v.decode(v.encode_target_grid(x),*x.shape[1:3])
        gt=s.rgb(x[:,None])
        return float(-10*(gt-y.float().clamp(0,1)).square().mean().log10())
    scores.append(list(map(measure,data)))
    r=scores[-1]
    print(step,r[0],statistics.mean(r),statistics.stdev(r),min(r),max(r),[measure(data[0]) for i in range(3)],flush=True)
 d=[b-a for a,b in zip(*scores)]
 print('change',statistics.mean(d),statistics.median(d),sum(v<0 for v in d),statistics.stdev(d))
 Path('stability.json').write_text(json.dumps(list(zip(ix,*scores))))
probe()
