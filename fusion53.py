from fusion51 import *
def refine(x,a,b,w,s,l,extra):
 base=combine(x,a,b,w,s,l,extra)[6:7]
 p=((rms(x-b)-.07)/.07).clamp(0,1)
 r=Y(x-base).relu()
 # matched Wiener shrinkage on the estimated rain layer
 h,k=r.shape[-2:]
 f=torch.fft.rfft2(r,norm='ortho')
 power=pool(f.abs().square(),5)
 diff=Y(a-b)
 noise=pool(torch.fft.rfft2(diff,norm='ortho').abs().square(),5)
 out=[base]
 for factor in [.3,1,3,10,30]:
  est=torch.fft.irfft2(f*power/(power+noise*factor+1e-10),s=(h,k),norm='ortho')
  for gain in [.3,.7,1.]:
   out.append(base+gain*(1-p)*(r-est.relu()))
 # Local covariance-based uncertainty: spatially whiten the rain residual
 for width in [3,5,9]:
  mean=pool(r,width)
  var=(pool(r*r,width)-mean.square()).clamp_min(1e-8)
  for strength in [.5,1.,2.]:
   correction=(r-mean)*(pool(diff.square(),width)*strength/var).clamp(0,.6)
   out.append(base+(1-p)*correction)
 return torch.cat(out).clamp(0,1)
@torch.no_grad()
def main():
 torch.cuda.set_per_process_memory_fraction(.25)
 with open('results53.csv','w',newline='') as f:
  writer=csv.writer(f)
  for ds in ['Rain100L','Rain100H']:
   for j in range(1,101):
    def load(sub):return torch.from_numpy(read(Path('test')/ds/sub/f'{j}.png').copy()).permute(2,0,1)[None].cuda()/255
    x=load('input')
    a,b=cached(f'pred11_{ds}_{j}.pt');w,s,l=cached(f'aux14_{ds}_{j}.pt')
    extra=cached(f'boost51_{ds}_{j}.pt') if rms(x-b)<.14 else None
    pred=refine(x,a,b,w,s,l,extra)
    sc=metrics(pred,load('target').expand_as(pred))
    writer.writerow([ds,j,*sc.flatten().tolist()]);f.flush()
if __name__=='__main__':main()
