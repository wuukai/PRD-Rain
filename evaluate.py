from fusion56 import *
from fusion55 import directional
from robust16 import multi,eight
import argparse

def load_models():
 base=Path(__file__).resolve().parent
 device='cuda' if torch.cuda.is_available() else 'cpu'
 m=Restormer()
 m.load_state_dict(torch.load(base/'v11/tune11.pt',map_location='cpu',weights_only=True))
 f=Fusion();f.load_state_dict(torch.load(base/'v8/fusion8.pt',map_location='cpu',weights_only=True)[0])
 m.to(device).eval();f.to(device).eval()
 return m,f,load56(base/'v44/head44_3.pt',device),device

@torch.no_grad()
def evaluate(path,models):
 m,f,net,device=models
 with Image.open(path) as im:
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

 # Compute both arms on identical background predictions.
 z=directional(x,a,b,weak,strong,low,extra)[2:3]
 preds=variants56(x,z,a,b,net)
 return torch.cat([x,z,preds[2:3]])[:,:,:h,:w]

def main():
 parser=argparse.ArgumentParser(description='Evaluate rainy input, V55 and V56')
 parser.add_argument('root',type=Path,help='test folder containing Rain100L and Rain100H')
 parser.add_argument('--output',type=Path,default=Path('rerun.csv'))
 args=parser.parse_args()
 models=load_models()
 with args.output.open('x',newline='') as file:
  writer=csv.writer(file)
  writer.writerow(['set','id','input_psnr','input_ssim','v55_psnr','v55_ssim','v56_psnr','v56_ssim'])
  for ds in ('Rain100L','Rain100H'):
   scores=[]
   for i in range(1,101):
    pred=evaluate(args.root/ds/'input'/f'{i}.png',models)
    gt=torch.from_numpy(read(args.root/ds/'target'/f'{i}.png').copy()).permute(2,0,1)[None].to(pred.device)/255
    val=metrics(pred,gt.expand_as(pred)).cpu().numpy().flatten()
    scores.append(val)
    writer.writerow([ds,i,*val]);file.flush()
   print(ds,np.mean(scores,axis=0))
if __name__=='__main__':main()
