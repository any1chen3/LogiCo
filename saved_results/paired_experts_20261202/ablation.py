"""Controlled paired-supervision ablation. Run from any directory in logico Conda."""
from pathlib import Path
import sys, json, gc, csv, os
import cv2
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent
PREV=OUT.parent/'component_50ep_20261201'
sys.path.insert(0,str(PREV))
from run import cfg,root,yaml,LogiCo,verify_rows,write_table,read_csv,score,compute_imagewise_log_metrics,FRUIT
from models.component_correction import describe,edited_features
from utils.utils import setup_seed

GROUPS=('single','fixed','gated')
CATS=('juice_bottle','breakfast_box','pushpins','screw_bag','splicing_connectors')
CACHE=next((root/'data').glob('mvtec_loco_cached-*'))
def status(cat,msg):
    line=f'{cat}: {msg}'
    print(line,flush=True)
    completed=[p.parent.name for p in OUT.glob('*/result.json')]
    page=OUT/'progress.html'
    tmp=page.with_suffix('.tmp')
    tmp.write_text('<meta charset=utf-8><meta http-equiv=refresh content=10><title>SMD experts</title><h1>SMD 配对监督实验</h1><p>'+line+'</p><p>已完成：'+', '.join(completed)+'</p>',encoding='utf8')
    tmp.replace(page)

def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)

class Experts(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.inputs=((0,1,2),(0,1,3),(0,3,4))
        channels=[(5,16)] if mode=='single' else [(3,9)]*3
        self.blocks=nn.ModuleList()
        for inc,width in channels:
            block=nn.Sequential(nn.Conv2d(inc,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,1,1))
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)
            self.blocks.append(block)
        if mode=='gated':
            self.gate=nn.Conv2d(5,3,1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
    def forward(self,x):
        if self.mode=='single': return self.blocks[0](x)
        parts=torch.cat([block(x[:,cols]) for cols,block in zip(self.inputs,self.blocks)],dim=1)
        weights=self.gate(x).sigmoid() if self.mode=='gated' else .5
        return (parts*weights).sum(1,keepdim=True)

def load_input(cat,rel):
    seg=root/'data/mvtec_loco_segmentations'/cat/rel.with_suffix('.png')
    lab=torch.from_numpy(np.array(Image.open(seg)))
    feat=torch.load(CACHE/cat/rel,map_location='cpu',weights_only=True)
    return lab,feat

@torch.no_grad()
def frozen_inputs(model,lab,feat,keys):
    lab=lab.cuda().float()
    feat=feat.cuda()
    low=model.resize_seg_map(lab,feat.shape[-2:])
    comp=model.lookup(low,model.get_comp_prototypes(feat,low))
    cr,hs=model.CRN(comp)
    sr=model.SRN(feat,hs[::-1])
    side=[]
    for recon,mean,std in [(cr,model.CRN_mean,model.CRN_std),(sr,model.SRN_mean,model.SRN_std)]:
        raw=model.cal_anomaly_maps(feat,recon)
        side.append((F.interpolate(raw,size=lab.shape[-2:],mode='bilinear',align_corners=True)-mean)/std)
    s=model.resize_seg_map(lab,model.SMD_size)
    z=model.SMD(model.get_one_hot_encoding(s))
    evidence=[]
    for mask,visual,key in zip(s,feat,keys):
        q=describe(mask.cpu().numpy().astype(np.int32),visual,model.comp_num)
        evidence.append(model.component_correction.evidence(q,key))
    x=torch.cat([z,torch.as_tensor(np.stack(evidence),device=z.device)],1)
    return x,torch.maximum(*side)

def fused(model,x,other,head):
    raw=(x[:,:1]+head(x)).sigmoid()
    smd=(F.interpolate(raw,size=other.shape[-2:],mode='bilinear',align_corners=True)-model.SMD_mean)/model.SMD_std
    heat=model.gaussian_kernel(torch.maximum(smd,other))
    return F.interpolate(heat,size=256,mode='bilinear',align_corners=False)[:,0]

def top(v,f):
    v=v.flatten()
    return v.topk(max(1,int(len(v)*f))).values.mean()

def objective(maps,mask,kind):
    a,b=maps
    # Compress the calibrated score range monotonically for stable margins.
    a=torch.asinh(a)
    b=torch.asinh(b)
    change=mask.any(0)
    if kind=='legal':
        return (top(a,.005)-top(b,.005)).abs()+(a-b).abs().mean()
    loss=F.relu(.05+top(a,.005)-top(b,.005))
    outside=~change
    bg=top(b[outside],.005) if outside.any() else b.new_zeros(())
    parts=[s for s in mask if s.any()]
    for part in parts:
        loss=loss+F.relu(.05+torch.maximum(bg,top(a[part],.1))-top(b[part],.1))/len(parts)
    if outside.any(): loss=loss+top((a[outside]-b[outside]).abs(),.005)
    return loss

def read_roles(lab):
    a=lab.numpy()
    components=[]
    for role in np.unique(a):
        _,ids,stats,_=cv2.connectedComponentsWithStats((a==role).astype('uint8'))
        for i in range(1,len(stats)):
            area=stats[i,4]
            if 128<=area<=a.size*.25:
                components.append((int(role),ids==i))
    return components

def liquid_patch(a):
    _,_,stats,_=cv2.connectedComponentsWithStats((a==3).astype('uint8'))
    h,w=a.shape
    x,y,bw,bh,_=max((r for r in stats[1:] if .3*h<r[1]<.7*h),key=lambda r:r[4])
    cx=x+bw/2
    mask=np.zeros_like(a,dtype=bool)
    mask[round(y-.095*h):round(y-.055*h),round(cx-.035*w):round(cx+.035*w)]=True
    return mask

def synthesize(cat,i,lab,feat,paths,flavours,rng):
    a=lab.numpy()
    altered=a.copy()
    masks=np.zeros((2,*a.shape),bool)
    kind='legal'
    # Matched editing: replace the sticker features in both anchor and intervention.
    if cat=='juice_bottle' and i%3!=2 and (a==3).any():
        flavour=flavours[i]
        same=[j for j,f in enumerate(flavours) if f==flavour and j!=i]
        donor_pool=same if i%2==0 else [j for j,f in enumerate(flavours) if f!=flavour]
        if same and donor_pool:
            role_mask=F.interpolate((lab==3)[None,None].float(),size=feat.shape[-2:],mode='nearest')[0,0].bool()
            anchors=[]
            excluded=[]
            for pool in [same,donor_pool]:
                j=int(rng.choice(pool))
                other,visual=load_input(cat,paths[j])
                selected=F.interpolate((other==3)[None,None].float(),size=feat.shape[-2:],mode='nearest')[0,0].bool()
                if not selected.any() or not role_mask.any(): break
                v=feat.clone()
                v[:,role_mask]=visual[:,selected].mean(1,keepdim=True)
                anchors.append(v)
                excluded.append(str(CACHE/cat/paths[j]))
            if len(anchors)==2:
                masks[0]=a==3
                masks[1]=liquid_patch(a)
                return lab,anchors[0],lab,anchors[1],masks,'legal' if i%2==0 else 'relation',excluded
    if i%7==0:
        # The same normal product translated as a whole preserves its internal relations.
        b=torch.roll(lab,8,1)
        v=torch.roll(feat,1,2)
        return lab,feat,b,v,masks,'legal',[]
    comps=read_roles(lab)
    if comps:
        role,region=comps[int(rng.integers(len(comps)))]
        ring=cv2.dilate(region.astype('uint8'),np.ones((5,5),'uint8')).astype(bool)&~region
        if ring.any():
            fill=np.bincount(a[ring]).argmax()
            if i%3==0:
                part=region
                kind='missing'
            elif i%3==1:
                yy,xx=np.where(region)
                part=region&(np.indices(a.shape)[1]>=np.median(xx))
                kind='shape'
            else:
                part=region
                kind='move'
            altered[part]=fill
            masks[0]=part
            if kind=='move':
                x,y,w,h=cv2.boundingRect(region.astype('uint8'))
                crop=region[y:y+h,x:x+w]
                locations=cv2.matchTemplate(((a==fill)&~region).astype('float32'),crop.astype('float32'),cv2.TM_CCORR)
                choices=np.argwhere(locations>region.sum()-.5)
                if len(choices):
                    dy,dx=choices[int(rng.integers(len(choices)))]
                    masks[1,dy:dy+h,dx:dx+w]=crop
                    altered[masks[1]]=role
                else: kind='missing'
    alt=torch.from_numpy(altered)
    v=edited_features(feat[None],lab[None],alt[None])[0]
    return lab,feat,alt,v,masks,kind,[]

def prepare(cat,model,folder):
    paths=sorted(p.relative_to(CACHE/cat) for p in (CACHE/cat/'train/good').glob('*.pkl'))
    flavours=[]
    if cat=='juice_bottle':
        for p in paths:
            a=np.array(Image.open(root/'data/mvtec_loco_segmentations'/cat/p.with_suffix('.png')))
            rgb=np.array(Image.open(root/'data/mvtec_loco'/cat/p.with_suffix('.png')).convert('RGB').resize(a.shape[::-1]))
            color=np.median(rgb[liquid_patch(a)],axis=0)
            centres=json.loads((OUT.parent/'context_e3_icon_swap/summary.json').read_text())['centres']
            flavours.append(min(centres,key=lambda k:np.linalg.norm(color-centres[k])))
    items=folder/'matched_pairs'
    items.mkdir(exist_ok=True)
    for i,p in enumerate(paths):
        target=items/f'{i:04}.pt'
        if target.exists(): continue
        lab,feat=load_input(cat,p)
        a,fa,b,fb,masks,kind,donors=synthesize(cat,i,lab,feat,paths,flavours,np.random.default_rng(987+i))
        key=str(CACHE/cat/p)
        # Exclude every contributing source from normal retrieval.
        removed={k:model.component_correction.bank.pop(k) for k in set(donors) if k in model.component_correction.bank}
        try: x,side=frozen_inputs(model,torch.stack([a,b]),torch.stack([fa,fb]),[key,key])
        finally: model.component_correction.bank.update(removed)
        masks=F.interpolate(torch.from_numpy(masks.astype('float32'))[None],size=256,mode='nearest')[0].bool()
        if not masks.any(): kind='legal'
        save(dict(x=x.cpu(),side=side.cpu(),mask=masks,kind=kind),target)
        if i%50==0: status(cat,f'准备配对 {i+1}/{len(paths)}')
    return sorted(items.glob('*.pt'))

def train(cat,model,folder,items,heads):
    opts={k:torch.optim.AdamW(h.parameters(),lr=.0002) for k,h in heads.items()}
    checkpoint=folder/'resume.pt'
    start=1
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cuda',weights_only=True)
        start=state['epoch']+1
        for k in GROUPS:
            heads[k].load_state_dict(state[k])
            opts[k].load_state_dict(state['opt'][k])
    pairs=[torch.load(p,map_location='cpu',weights_only=True) for p in items] if start<=50 else []
    for epoch in range(start,51):
        losses={k:[] for k in GROUPS}
        for idx in np.random.default_rng(42+epoch).permutation(len(items)):
            pair={k:v.cuda() if torch.is_tensor(v) else v for k,v in pairs[idx].items()}
            for k in GROUPS:
                opt=opts[k]
                opt.zero_grad()
                loss=objective(fused(model,pair['x'],pair['side'],heads[k]),pair['mask'],pair['kind'])
                if not torch.isfinite(loss): raise ValueError('nonfinite loss '+k)
                loss.backward()
                nn.utils.clip_grad_norm_(heads[k].parameters(),.1)
                opt.step()
                losses[k].append(loss.item())
        state={k:h.state_dict() for k,h in heads.items()}
        state.update(epoch=epoch,opt={k:o.state_dict() for k,o in opts.items()})
        save(state,checkpoint)
        if epoch in (1,5,10,20,30,40,50): save(state,folder/f'heads_{epoch}.pt')
        row={k:float(np.mean(v)) for k,v in losses.items()}
        with (folder/'loss.csv').open('a',newline='') as f:
            w=csv.writer(f)
            if f.tell()==0: w.writerow(['epoch',*GROUPS])
            w.writerow([epoch,*row.values()])
        status(cat,f'{epoch}/50 轮 {row}')

@torch.no_grad()
def test(cat,model,folder,heads):
    rows=verify_rows(cat)
    records={k:[] for k in GROUPS}
    for i in range(0,len(rows),2):
        paths=[Path(r['image_path']) for r in rows[i:i+2]]
        data=[load_input(cat,Path('test')/p.parent.name/(p.stem+'.pkl')) for p in paths]
        x,side=frozen_inputs(model,torch.stack([d[0] for d in data]),torch.stack([d[1] for d in data]),[None]*len(data))
        for k,h in heads.items():
            for p,heat in zip(paths,fused(model,x,side,h)):
                assert torch.isfinite(heat).all()
                dest=folder/k/'maps'/p.parent.name
                dest.mkdir(parents=True,exist_ok=True)
                np.savez(dest/(p.stem+'.npz'),**{k:heat.cpu().numpy()})
                records[k].append(dict(image_path=str(p),label=int(p.parent.name!='good'),score=top(heat,.005).item()))
    metrics=[]
    for k in GROUPS:
        status(cat,'测试指标 '+k)
        dest=folder/k
        rr=records[k]
        write_table(dest/'scores.csv',rr)
        m=compute_imagewise_log_metrics([r['score'] for r in rr],[r['label'] for r in rr],[r['image_path'] for r in rr])
        m.update(score(cat,rows,dest,k))
        regions=read_csv(dest/(k+'_regions.csv'))
        m['focus_spro']=np.mean([float(r['spro']) for r in regions if cat!='breakfast_box' or r['defect'] in FRUIT])
        metrics.append(m)
    (folder/'result.json').write_text(json.dumps(metrics,indent=2))

def run(cat):
    folder=OUT/cat
    folder.mkdir(exist_ok=True)
    names=yaml.safe_load((root/'configs/segmentations/mvtec_loco'/f'{cat}.yaml').read_text())['prompts']
    model=LogiCo(**cfg.model,encoder=nn.Identity(),comp_num=len(names),encoder_feat_dim=cfg.encoder_feat_dim,device='cuda:0')
    model.load_ckpt(PREV/cat/'correction_epoch_50.pkl')
    base=torch.load(OUT.parent/'occurrence_union_train/mvtec_loco'/cat/'LogiCo_epoch_200_ckpt.pkl',map_location='cpu',mmap=True,weights_only=True)
    for branch in ('CRN','SRN','SMD'):
        for key in ('mean','std'): setattr(model,branch+'_'+key,base[branch+'_'+key])
    del base
    model.eval().requires_grad_(False)
    items=prepare(cat,model,folder)
    heads={}
    for k in GROUPS:
        setup_seed(42)
        heads[k]=Experts(k).cuda()
    train(cat,model,folder,items,heads)
    test(cat,model,folder,heads)

if __name__=='__main__':
    totals=[]
    for cat in CATS:
        result=OUT/cat/'result.json'
        if not result.exists(): run(cat)
        totals.extend(json.loads(result.read_text()))
        write_table(OUT/'metrics.csv',totals)
        gc.collect()
        torch.cuda.empty_cache()
    status('五类','全部完成')
