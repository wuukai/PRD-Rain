from tune11 import *
@torch.no_grad()
def multi(model,net,x):
 preds=[]
 for t in [False,True]:
  for v in [False,True]:
   z=x.transpose(-2,-1) if t else x
   if v:z=z.flip(-2)
   inp=views(model,z)
   a=torch.stack([inp[:,3:6],net(inp)[1]])
   if v:a=a.flip(-2)
   if t:a=a.transpose(-2,-1)
   preds.append(a)
 return torch.stack(preds).mean(0)
@torch.no_grad()
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
 torch.cuda.set_per_process_memory_fraction(.32)
 m=netload('tune11.pt').eval()
 f=Fusion().cuda();f.load_state_dict(torch.load('fusion8.pt',map_location='cpu',weights_only=True)[0]);f.eval()
 orig=netload().eval()
 with open(f'eval11_{rank}.csv','w',newline='') as file:
  writer=csv.writer(file)
  for j in range(rank+1,101,int(os.environ['WORLD_SIZE'])):
   for ds in ['Rain100L','Rain100H']:
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{j}.png').copy()).permute(2,0,1)[None].cuda()/255
    x,y=load('input'),load('target')
    a,b=multi(m,f,x)
    c=multi(orig,f,x)[1]
    scores=torch.stack([metrics(v,y)[0] for v in [a,b,c,(b+c)/2,.75*b+.25*c]])
    writer.writerow([ds,j,*scores.flatten().tolist()]);file.flush()
    print(ds,j,scores[:,0].tolist(),flush=True)
if __name__=='__main__':main()
