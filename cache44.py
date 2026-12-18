from layer14 import *
from spatial37 import candidates
@torch.no_grad()
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.cuda.set_per_process_memory_fraction(.28)
 m=netload('tune11.pt').eval()
 f=Fusion().cuda();f.load_state_dict(torch.load('fusion8.pt',map_location='cpu',weights_only=True)[0]);f.eval()
 train,rest,val=split()
 rng=random.Random(445);rng.shuffle(train);rng.shuffle(rest)
 pool=train[:256]+rest[:128]
 folder=Path('train44');folder.mkdir(exist_ok=True)
 for i in range(rank,len(pool),4):
  dest=folder/f'{i}.pt'
  if dest.exists():continue
  x,y=(crop(pool[i],random.Random(731+i),128).cuda()/255).unbind(0)
  x=x[None]
  a,b=multi(m,f,x).half().float()
  p=(x-b).square().mean().sqrt()
  weak=eight(m,(b+.8*(x-b)).clamp(0,1)).half().float() if p>.07 else a
  strong=eight(m,(b+1.12*(x-b)).clamp(0,1)).half().float() if p<.14 else a
  z=candidates(x,a,b,weak,strong)[0].clamp(0,1)
  torch.save(torch.cat([x,y[None],z,a,b],1).half().cpu(),dest)
  if i%64<4:print(rank,i,flush=True)
if __name__=='__main__':main()
