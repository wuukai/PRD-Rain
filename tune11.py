from fusion8 import *
def split():
 groups={}
 for line in Path('../boost_v6/pairs.tsv').read_text().splitlines():
  q=tuple(line.split('\t'))
  key=hashlib.sha256(Path(q[1]).read_bytes()).digest()
  groups.setdefault(key,[]).append(q)
 keys=sorted(groups)
 def source(q):
  with Image.open(q[0]) as im:return tuple(sorted(im.size)) in [(320,480),(321,481)]
 selected=[k for k in keys[64:] if source(groups[k][0])]
 assert len(selected)>=40,len(selected)
 hold=set(selected[::max(1,len(selected)//32)][:32])
 rng=random.Random(43)
 val=[rng.choice(groups[k]) for k in sorted(hold)]
 train=[q for k in selected if k not in hold for q in groups[k]]
 rest=[q for k in keys[64:] if k not in hold for q in groups[k]]
 return train,rest,val
def netload(path=None):
 m=Restormer()
 sd=torch.load(path or 'deraining.pth',map_location='cpu',weights_only=True)
 m.load_state_dict(sd if path else sd['params'])
 return m.cuda()
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
 torch.cuda.set_per_process_memory_fraction(.32);dist.init_process_group('nccl')
 world=dist.get_world_size();rng=random.Random(117+rank);torch.manual_seed(407)
 train,rest,valid=split()
 if not rank:print('matched',len(train),'all',len(rest),'validation',len(valid),flush=True)
 val=[(crop(q,random.Random(i),192).cuda()/255).unbind(0) for i,q in enumerate(valid) if i%world==rank]
 model=netload()
 ema=deepcopy(model).requires_grad_(False).eval()
 ddp=nn.parallel.DistributedDataParallel(model,device_ids=[rank],gradient_as_bucket_view=True)
 opt=torch.optim.AdamW(model.parameters(),lr=1.2e-5,weight_decay=.0001)
 n=800
 sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n,eta_min=1.e-6)
 best=-1
 for i in range(n+1):
  if i:
   pairs=[rng.choice(train if rng.random()<.85 else rest) for _ in range(2)]
   x,y=(torch.stack([crop(q,rng,128) for q in pairs]).cuda()/255).unbind(1)
   if rng.random()<.5:x,y=x.flip(-2),y.flip(-2)
   pred=ddp(x)
   diff=pred-y
   luma=(diff*diff.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1)
   loss=(luma.square().mean((1,2))+1e-6).log().mean()+10*(diff.square()+1e-6).sqrt().mean()
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True);opt.step();sch.step()
   with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),max(.035,1/(1+i)))
  if i==1 or i%100==0:
   with torch.no_grad():
    s=torch.cat([metrics(ema(x[None]),y[None]) for x,y in val]).sum(0)
    dist.all_reduce(s);s/=len(valid)
    if not rank:
     print(i,s.tolist(),flush=True)
     if float(s[0])>best:
      torch.save(ema.state_dict(),'tune11.tmp');os.replace('tune11.tmp','tune11.pt')
    best=max(best,float(s[0]))
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
