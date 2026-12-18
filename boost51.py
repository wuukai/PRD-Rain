from layer14 import *
@torch.no_grad()
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.cuda.set_per_process_memory_fraction(.27)
 m=netload('tune11.pt').eval()
 for j in range(rank+1,101,4):
  for ds in ['Rain100L','Rain100H']:
   dest=Path(f'boost51_{ds}_{j}.pt')
   if dest.exists():continue
   x=torch.from_numpy(read(Path('test')/ds/'input'/f'{j}.png').copy()).permute(2,0,1)[None].cuda()/255
   a,b=torch.load(f'pred11_{ds}_{j}.pt',weights_only=True,map_location='cpu').float().cuda().chunk(2,1)
   if (x-b).square().mean().sqrt()>=.14:continue
   vals=[eight(m,(b+k*(x-b)).clamp(0,1)) for k in [1.3,1.55,2.0]]
   torch.save(torch.cat(vals,1).half().cpu(),dest)
   print(ds,j,flush=True)
if __name__=='__main__':main()
