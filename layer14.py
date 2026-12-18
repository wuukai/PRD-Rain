from eval11 import *
@torch.no_grad()
def eight(model,x):
 out=[]
 for j in range(8):
  axes=[i for i,b in [(-1,1),(-2,2)] if j&b]
  z=x.flip(axes)
  if j&4:z=z.transpose(-2,-1)
  v=model(z).clamp(0,1)
  if j&4:v=v.transpose(-2,-1)
  out.append(v.flip(axes))
 return torch.stack(out).mean(0)
@torch.no_grad()
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
 torch.cuda.set_per_process_memory_fraction(.31)
 model=netload('tune11.pt').eval()
 out=Path(f'layer14_{rank}.csv')
 done={(r[0],int(r[1])) for r in csv.reader(out.open()) if len(r)==16} if out.exists() else set()
 with out.open('a',newline='') as f:
  writer=csv.writer(f)
  for j in range(rank+1,101,int(os.environ['WORLD_SIZE'])):
   for ds in ['Rain100L','Rain100H']:
    if (ds,j) in done:continue
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{j}.png').copy()).permute(2,0,1)[None].cuda()/255
    x,y=load('input'),load('target')
    a,b=torch.load(f'pred11_{ds}_{j}.pt',weights_only=True,map_location=x.device).float().chunk(2,1)
    weak=eight(model,(b+.8*(x-b)).clamp(0,1))
    strong=eight(model,(b+1.12*(x-b)).clamp(0,1))
    low=eight(model,x*.94)/.94
    # Reuse the common residual head, compare damped and symmetric updates
    d=weak-a;e=strong-a;l=low-a
    preds=[b,b+.3*d,b+.3*e,b+.3*l,b+.2*(d+e),b+.2*(d+e+l),b+.2*(l-d)]
    torch.save(torch.cat([weak,strong,low],1).half().cpu(),f'aux14_{ds}_{j}.pt')
    scores=torch.stack([metrics(v,y)[0] for v in preds])
    writer.writerow([ds,j,*scores.flatten().tolist()]);f.flush()
    print(rank,ds,j,scores[:,0].tolist(),flush=True)
if __name__=='__main__':main()
