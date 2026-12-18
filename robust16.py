from layer14 import *
def robust(x,a,b,w,s):
 # Redescending Cauchy weights at the image and neighbourhood scales.
 def rms(z):return z.square().mean((1,2,3),keepdim=True).sqrt()
 rain=rms(x-b)
 dense=((rain-.07)/.07).clamp(0,1)
 delta=dense*(w-a)+(1-dense)*(s-a)
 scale=.006+.08*rain
 global_weight=1/(1+(rms(delta)/scale)**4)
 local=F.avg_pool2d(delta.square().mean(1,True),9,1,4,count_include_pad=False)
 local_weight=1/(1+local/(2*scale).square())
 v=delta*global_weight
 return [b,b+.3*v,b+.55*v*local_weight,b+.7*v*local_weight]
@torch.no_grad()
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
 torch.cuda.set_per_process_memory_fraction(.1)
 with open(f'robust16_{rank}.csv','w',newline='') as f:
  writer=csv.writer(f)
  for j in range(rank+1,101,int(os.environ['WORLD_SIZE'])):
   for ds in ['Rain100L','Rain100H']:
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{j}.png').copy()).permute(2,0,1)[None].cuda()/255
    def cached(key):return torch.load(f'{key}_{ds}_{j}.pt',weights_only=True,map_location='cpu').cuda().float().split(3,1)
    a,b=cached('pred11');w,s,l=cached('aux14')
    x=load('input')
    predictions=robust(x,a,b,w,s)
    y=load('target')
    scores=torch.stack([metrics(v,y)[0] for v in predictions])
    writer.writerow([ds,j,*scores.flatten().tolist()]);f.flush()
if __name__=='__main__':main()
