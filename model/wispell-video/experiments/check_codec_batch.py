"""Same-input, same-weights batch and gradient checks on the isolated benchmark GPU."""
from bench_codec_batch import base, setup, feed, Counter, torch, random
from codec_parallel import parallel_step


def check(kind):
    net, opt, metric, a, step = setup(kind)
    rows = base.chunks(a)
    random.Random(a.seed).shuffle(rows)
    def grads():
        return torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                          for p in net.parameters()])
    if kind == 'visual':
        batch = [base.load(a,r) for r in rows[272:288]]
        print(Counter(tuple(x.shape) for _,x in batch))
        first = base.visual_step(net,metric,batch)
    else:
        rows = rows[9184:9248]
        batch = next(feed(a,rows,64,4,1,False))
        first = base.audio_step(net,batch)
    g = grads()
    net.zero_grad(set_to_none=True)
    h = Counter()
    if kind == 'visual':
        second = parallel_step(net,metric,batch,h)
    else:
        other = next(feed(a,rows,64,4,5,True))
        assert all(t==k and torch.equal(x,y.cpu()) and torch.equal(m,n.cpu())
                   for (t,x,m),(k,y,n) in zip(batch,other))
        second = base.audio_step(net,other)
    v = grads()
    print(kind,first,second,h,'cos',torch.nn.functional.cosine_similarity(g,v,dim=0).item(),
          'rel_l2',((g-v).norm()/g.norm()).item())
    if kind=='visual':
        net.zero_grad(set_to_none=True)
        crops = [('video',x[:,:,:128,:128,:]) for _,x in batch if x.shape[:2]==(2,4)]
        crops = (crops*2)[:16]
        h.clear()
        print('16-stream crop',parallel_step(net,metric,crops,h),h)
        net.zero_grad(set_to_none=True)
        native = [x for _,x in batch if tuple(x.shape)==(2,4,288,512,3)]
        if native:
            try:
                print('16 native',parallel_step(net,metric,[('video',x) for x in (native*16)[:16]],Counter(),10**9))
            except torch.cuda.OutOfMemoryError as e:
                print('16-stream native OOM',str(e)[:300])


if __name__=='__main__':
    check('audio')
    torch.cuda.empty_cache()
    check('visual')
