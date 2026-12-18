from color import *
from restormer_arch import Restormer
from copy import deepcopy
import csv
class Fusion(nn.Module):
 def __init__(self):
  super().__init__()
  self.feat=nn.Sequential(nn.Conv2d(15,32,3,padding=1),nn.GELU(),Res(32),Res(32),Res(32))
  self.head=nn.Conv2d(32,6,3,padding=1)
  nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
 def forward(self,x):
  raw,a,b,c,spread=x.chunk(5,1)
  f=torch.cat([a,raw-a,(b-a)*16,(c-a)*16,spread*16],1)
  w,d=self.head(self.feat(f)).chunk(2,1)
  out=(torch.stack([a,b,c],1)*w.softmax(1).unsqueeze(2)).sum(1)
  return out,out+.04*d.tanh()
@torch.no_grad()
def views(m,x):
 h,w=x.shape[-2:]
 def infer(z,k):
  z=F.pad(z,(k,(-w-k)%8+8,k,(-h-k)%8+8),'reflect') if k else F.pad(z,(0,-w%8,0,-h%8),'reflect')
  return m(z)[:,:,k:k+h,k:k+w].clamp(0,1)
 a=infer(x,0);b=infer(x.flip(-1),0).flip(-1)
 c=infer(x,4);d=infer(x.flip(-1),4).flip(-1)
 return torch.cat([x,(a+b)/2,(c+d)/2,(a+c)/2,(a-b).abs()],1)
def metrics(a,b):
 def y(x):return ((x.clamp(0,1)*255).round()/255*x.new_tensor([65.481,128.553,24.966])[None,:,None,None]).sum(1,True)/255+16/255
 u,v=y(a),y(b)
 filt=torch.arange(-5,6,device=a.device).float()
 k=(-filt.square()/4.5).softmax(0)
 avg=lambda z:F.conv2d(z,(k[:,None]*k)[None,None])
 m,n=avg(u),avg(v)
 ss=((2*m*n+.0001)*(2*(avg(u*v)-m*n)+.0009))/((m*m+n*n+.0001)*(avg(u*u+v*v)-m*m-n*n+.0009))
 return torch.stack([-10*(u-v).square().mean((1,2,3)).clamp_min(1e-12).log10(),ss.mean((1,2,3))],1)
def outputs(net,x):
 a=x[:,3:6];b=x[:,6:9]
 return [a,(a+b)/2,*net(x)]
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
 torch.cuda.set_per_process_memory_fraction(.29);dist.init_process_group('nccl')
 world=dist.get_world_size()
 torch.manual_seed(240);rng=random.Random(981+rank)
 model=Restormer()
 model.load_state_dict(torch.load('deraining.pth',weights_only=True,map_location='cpu')['params'])
 model.cuda().eval().requires_grad_(False)
 groups={}
 for line in Path('../boost_v6/pairs.tsv').read_text().splitlines():
  q=tuple(line.split('\t'));groups.setdefault(hashlib.sha256(Path(q[1]).read_bytes()).digest(),[]).append(q)
 keys=sorted(groups);train=[q for k in keys[64:] for q in groups[k]]
 rng0=random.Random(883);rng0.shuffle(train)
 def cache(pairs,seed):
  buf=[]
  for i,q in enumerate(pairs):
   x,y=(crop(q,random.Random(seed+i*world+rank),128).cuda()/255).unbind(0)
   buf.append(torch.cat([views(model,x[None]),y[None]],1).half())
   if i%32==0 and rank==0:print('cache',seed,i,flush=True)
  return torch.cat(buf)
 val=cache([groups[k][0] for k in keys[:64]][rank::world],900)
 data=cache(train[rank:1024:world],10000)
 net=Fusion().cuda()
 ddp=nn.parallel.DistributedDataParallel(net,device_ids=[rank])
 ema=deepcopy(net).eval().requires_grad_(False)
 opt=torch.optim.AdamW(net.parameters(),lr=.00025)
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1500,eta_min=.00001)
 best=-1
 for i in range(1501):
  if i:
   a,b=rng.randrange(65),rng.randrange(65)
   z=data[torch.randint(len(data),(6,),device='cuda'),:,a:a+64,b:b+64].float()
   x,y=z[:,:15],z[:,15:]
   preds=ddp(x)
   loss=sum(((v-y).square().mean((1,2,3))+1e-6).log().mean() for v in preds)
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step();sched.step()
   with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.03,1/(1+i)))
  if i%250==0:
   with torch.no_grad():
    z=val.float()
    scores=torch.stack([metrics(v,z[:,15:]).mean(0) for v in outputs(ema,z[:,:15])])
    dist.all_reduce(scores);scores/=world
    idx=int(scores[:,0].argmax());score=float(scores[idx,0])
    if rank==0:
     print('validation',i,scores.tolist(),flush=True)
     if score>best:torch.save((ema.state_dict(),idx,i),'fusion8.pt')
    best=max(best,score)
 dist.barrier()
 state,idx,step=torch.load('fusion8.pt',map_location='cpu',weights_only=True)
 ema.load_state_dict(state)
 with open(f'fusion8_{rank}.csv','w',newline='') as file,torch.no_grad():
  writer=csv.writer(file)
  for ds in ['Rain100L','Rain100H']:
   stats=[]
   for j in range(rank+1,101,world):
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{j}.png').copy()).permute(2,0,1)[None].cuda()/255
    x,y=load('input'),load('target')
    s=torch.stack([metrics(v,y)[0] for v in outputs(ema,views(model,x))])
    stats.append(s);writer.writerow([ds,j,idx,step,*s.flatten().tolist()]);file.flush()
   total=torch.stack(stats).sum(0);dist.all_reduce(total)
   if rank==0:print(ds,'selected',idx,step,(total/100).tolist(),flush=True)
 dist.destroy_process_group()
if __name__=='__main__':main()
