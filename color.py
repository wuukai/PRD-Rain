import torch, random, os, time, math, hashlib
from pathlib import Path
from PIL import Image
import numpy as np
from torch import nn,distributed as dist
import torch.nn.functional as F
class Res(nn.Module):
 def __init__(self,c):
  super().__init__()
  self.f=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.GELU(),nn.Conv2d(c,c,3,padding=1))
 def forward(self,x):return x+self.f(x)*.2
def stage(a,b,k=1):
 return nn.Sequential(nn.Conv2d(a,b,3,k,1),Res(b),Res(b))
class Color(nn.Module):
 def __init__(self):
  super().__init__()
  self.a=stage(3,32);self.b=stage(32,64,2);self.c=stage(64,96,2)
  self.d=stage(160,64);self.e=stage(96,32);self.out=nn.Conv2d(32,4,3,padding=1)
  self.ref=nn.Sequential(stage(11,32),nn.Conv2d(32,3,3,padding=1))
 def forward(self,x,y=None,phase=1):
  cat=lambda a,b:torch.cat([a,F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)],1)
  a=self.a(x);b=self.b(a);c=self.c(b)
  h=self.out(self.e(cat(a,self.d(cat(b,c))))).float()
  p=h[:,:1].sigmoid();base=x-h[:,1:]*(.1+.9*p)
  cond=torch.cat([x,base.detach(),p.detach()],1)
  def predict(z,t):return self.ref(torch.cat([cond,z,t.expand_as(p)],1)).float()
  if y is None:
   if phase<3:return base
   z=torch.zeros_like(x)
   for t in (1.,.5):
    d=predict(z,torch.full_like(p,t));z=d*.70710678
   return base+d*p/16
  err=base-y
  mask=((x-y).abs().mean(1,True)*24).clamp(0,1)
  loss=(err.square()+1e-6).sqrt().mean()+.02*(p-mask).abs().mean()
  if phase>=2:
   loss=loss+0.5*((1-mask)*err.abs()).mean()+.1*sum(err.diff(dim=i).abs().mean() for i in (2,3))
  if phase==3:
   r=(y-base.detach())*16
   t=torch.rand(len(x),1,1,1,device=x.device);t[::2]=1
   z=r*(t*math.pi/2).cos()+torch.randn_like(r)*(t*math.pi/2).sin();z[::2]=0
   d=predict(z,t)
   loss=loss+.02*F.smooth_l1_loss(d,r)+.5*(err+d*p/16).abs().mean()
  return loss
def read(path):
 with Image.open(path) as im:return np.asarray(im.convert('RGB'))
def crop(pair,rng,size):
 x,y=map(read,pair)
 assert x.shape==y.shape and min(x.shape[:2])>=size,pair
 i,j=[rng.randint(0,n-size) for n in x.shape[:2]]
 z=np.stack([v[i:i+size,j:j+size] for v in (x,y)])
 return torch.from_numpy((z if rng.random()<.5 else z[:,:,::-1]).copy()).permute(0,3,1,2)
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
 torch.cuda.set_per_process_memory_fraction(.18);dist.init_process_group('nccl')
 torch.manual_seed(42+rank);rng=random.Random(42+rank)
 pairs=[tuple(line.split('\t')) for line in Path('pairs.tsv').read_text().splitlines()]
 groups={}
 for pair in pairs:
  key=hashlib.sha256(Path(pair[1]).read_bytes()).digest()
  groups.setdefault(key,[]).append(pair)
 keys=sorted(groups);assert len(keys)>100
 valid=[groups[k][0] for k in keys[:64]]
 train=[pair for k in keys[64:] for pair in groups[k]]
 val=torch.stack([crop(q,random.Random(i),128) for i,q in enumerate(valid[rank::dist.get_world_size()])]).cuda()/255
 model=Color().cuda()
 ddp=nn.parallel.DistributedDataParallel(model,device_ids=[rank],find_unused_parameters=True)
 if rank==0:print('train',len(train),'val',len(valid),'params',sum(p.numel() for p in model.parameters()),flush=True)
 for phase,steps,lr in [(1,6000,.00035),(2,3000,.00015),(3,3000,.00008)]:
  opt=torch.optim.AdamW(model.parameters(),lr=lr)
  sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr*.15)
  best=-1
  for step in range(1,steps+1):
   x,y=(torch.stack([crop(rng.choice(train),rng,96) for _ in range(4)]).cuda()/255).unbind(1)
   loss=ddp(x,y,phase);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1)
   opt.step();sched.step()
   if step in [1,50] or step%250==0:
    with torch.no_grad():
     scores=[]
     for mode in (1,phase):
      err=torch.cat([(model(v[:,0],phase=mode).clamp(0,1)-v[:,1]).square().mean((1,2,3)) for v in val.split(2)])
      score=-10*err.log10().mean();dist.all_reduce(score);scores.append(score.item()/dist.get_world_size())
     if rank==0:
      print(phase,step,loss.item(),scores,flush=True)
      if scores[-1]>best:
       torch.save(model.state_dict(),'stage%d.tmp'%phase);os.replace('stage%d.tmp'%phase,'stage%d.pt'%phase)
     best=max(best,scores[-1])
   time.sleep(.06)
  dist.barrier();model.load_state_dict(torch.load('stage%d.pt'%phase,map_location='cpu',weights_only=True))
 dist.destroy_process_group()
if __name__=='__main__':main()
