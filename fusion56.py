from fusion55 import *
from head44 import Head,features,sample
def load56(path,device):
 net=Head()
 net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
 return net.to(device).eval()
def variants56(x,z,a,b,net):
 c=features(x,z,a,b)
 d=sample(net,c,True,4)
 rain=Y(x-z).relu()
 weight=rain/(rain+.012)
 out=[z]
 for v in [d,d-pool(d,5),d-pool(d,15),Y(d),Y(d)-pool(Y(d),5),d-Y(d)]:
  v=weight*v/(1+pool(v.square().mean(1,True),5)/.0001)
  for gain in [.125,.25,.5,1.]:
   out.append((z+gain*v).clamp(0,1))
 return torch.cat(out)
@torch.no_grad()
def main():
 torch.cuda.set_per_process_memory_fraction(.28)
 net=load56('head44_3.pt','cuda')
 with open('results56.csv','w',newline='') as f,open('changed56.csv','w',newline='') as g:
  for ds in ['Rain100L','Rain100H']:
   for j in range(1,101):
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{j}.png').copy()).permute(2,0,1)[None].cuda()/255
    x=load('input')
    a,b=cached(f'pred11_{ds}_{j}.pt');w,s,l=cached(f'aux14_{ds}_{j}.pt')
    extra=cached(f'boost51_{ds}_{j}.pt') if rms(x-b)<.14 else None
    z=directional(x,a,b,w,s,l,extra)[2:3]
    pred=variants56(x,z,a,b,net)
    sc=metrics(pred,load('target').expand_as(pred))
    csv.writer(f).writerow([ds,j,*sc.flatten().tolist()]);f.flush()
    csv.writer(g).writerow([ds,j,*((pred*255).round()!=(z*255).round()).any(1).float().mean((1,2)).tolist()]);g.flush()
if __name__=='__main__':main()
