from robust16 import robust,eight,multi,netload,Fusion,torch,Path,Image,np,F,Restormer
import argparse
from fusion56 import load56,variants56
from fusion55 import directional
@torch.no_grad()
def run():
 parser=argparse.ArgumentParser()
 parser.add_argument('input',type=Path)
 parser.add_argument('output',type=Path)
 args=parser.parse_args()
 if args.output.exists():raise FileExistsError(args.output)
 base=Path(__file__).resolve().parent
 device='cuda' if torch.cuda.is_available() else 'cpu'
 m=Restormer()
 m.load_state_dict(torch.load(base/'v11/tune11.pt',map_location='cpu',weights_only=True))
 f=Fusion();f.load_state_dict(torch.load(base/'v8/fusion8.pt',map_location='cpu',weights_only=True)[0])
 m.to(device).eval();f.to(device).eval()
 with Image.open(args.input) as im:
  x=torch.tensor(np.array(im.convert('RGB')),device=device).permute(2,0,1)[None]/255
 h,w=x.shape[-2:]
 if min(h,w)<32:raise ValueError('Minimum side is 32 pixels')
 x=F.pad(x,(0,-w%8,0,-h%8),'reflect')
 a,b=multi(m,f,x).half().float()
 rain=((x-b).square().mean().sqrt()-.07)/.07
 def estimate(k):return eight(m,(b+k*(x-b)).clamp(0,1)).half().float()
 weak=estimate(.80) if rain>0 else a
 strong=estimate(1.12) if rain<1 else a
 low=(eight(m,x*.94)/.94).half().float()
 extra=[a,a,estimate(2.)] if rain<1 else None
 out=directional(x,a,b,weak,strong,low,extra)[2:3]
 net=load56(base/'v44/head44_3.pt',device)
 out=variants56(x,out,a,b,net)[2:3]
 arr=(out[0,:,:h,:w].clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()
 Image.fromarray(arr).save(args.output,format='PNG')
if __name__=='__main__':run()


