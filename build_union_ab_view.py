"""Build the offline paired localization viewer from saved real-test predictions."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from ab_comparison_dashboard import CATS, ROOT, folder
from context_prediction.e6_frozen import read_csv, config, LOW, STEP
from utils.spro.image import GroundTruthMap
from utils.spro.spro import IMAGE_SIZE

RESULT = ROOT/'saved_results/occurrence_union_ab'
VIEW = ROOT/'ab_comparison_view'
NEAREST = Image.Resampling.NEAREST


def truth(c, image):
    return GroundTruthMap.read_from_png_dir(str(ROOT/'data/mvtec_loco'/c/'ground_truth/logical_anomalies'/image),config(c))


def bins(heat):
    return np.floor((heat.astype(np.float64)-LOW)/STEP).astype(np.int32)


def new_points(c):
    hist = {k:np.zeros(262144,np.int64) for k in ('A','B')}
    for kind in ('good','logical_anomalies'):
        for path in sorted((RESULT/c/'maps'/kind).glob('*.npz')):
            bg = None if kind=='good' else ~truth(c,path.stem).get_or_over_channels()
            with np.load(path) as maps:
                for k in hist:
                    arr=cv2.resize(maps[k],IMAGE_SIZE[c],interpolation=cv2.INTER_LINEAR)
                    counts=np.bincount(bins(arr.ravel() if bg is None else arr[bg]))
                    if len(counts)>len(hist[k]):
                        hist[k]=np.pad(hist[k],(0,len(counts)-len(hist[k])))
                    hist[k][:len(counts)]+=counts
    points={}
    for k,h in hist.items():
        rates=h[::-1].cumsum()[::-1]/h.sum()
        points[k]={}
        for budget in (1,5):
            cut=int(np.flatnonzero(rates<=budget/100)[0])
            points[k][budget]=dict(cut=cut,threshold=LOW+cut*STEP,actual_fpr=float(rates[cut]))
    return points


def build_category(c,meta):
    points=new_points(c)
    old=json.loads((folder(c)/'diagnosis/diagnosis.json').read_text(encoding='utf-8'))['variants']
    sizes=IMAGE_SIZE[c]
    thumb=tuple(round(v*440/max(sizes)) for v in sizes)
    scores={Path(r['image_path']).name:float(r['shared_score_A']) for r in read_csv(RESULT/c/'scores.csv')
            if Path(r['image_path']).parent.name=='logical_anomalies'}
    rows=[]
    for name,new_score in sorted(scores.items()):
        stem=Path(name).stem
        rel=Path('logical_anomalies')/(stem+'.npz')
        dest=VIEW/'union'/c/stem
        dest.mkdir(exist_ok=True,parents=True)
        gt=truth(c,stem)
        def mask_image(arr,file):
            Image.fromarray(arr.astype(np.uint8)*255).resize(thumb,NEAREST).save(dest/file)
        with Image.open(ROOT/'data/mvtec_loco'/c/'test/logical_anomalies'/name) as rgb:
            rgb.convert('RGB').resize(thumb,Image.Resampling.LANCZOS).save(dest/'rgb.jpg',quality=90)
        mask_image(gt.get_or_over_channels(),'gt.png')
        for i,ch in enumerate(gt.channels):
            mask_image(ch.bool_array,f'gt{i}.png')
        row=dict(image=name, defects=[ch.defect_config.defect_name for ch in gt.channels], score=new_score, spro={})
        for model,path in [('old',folder(c)/'maps'/rel),('new',RESULT/c/'maps'/rel)]:
            with np.load(path) as maps:
                lo=min(float(maps[k].min()) for k in ('A','B'))
                hi=max(float(maps[k].max()) for k in ('A','B'))
                for k in ('A','B'):
                    key=model+k
                    data=maps[k]
                    color=cv2.applyColorMap(np.uint8(255*(data-lo)/max(hi-lo,1e-12)),cv2.COLORMAP_INFERNO)
                    Image.fromarray(color[:,:,::-1]).resize(thumb,Image.Resampling.BILINEAR).save(dest/(key+'.jpg'),quality=90)
                    arr=cv2.resize(data,sizes,interpolation=cv2.INTER_LINEAR)
                    ids=bins(arr) if model=='new' else None
                    if model=='old':
                        # Match the float64 threshold comparison used by the historical sPRO search.
                        arr=arr.astype(np.float64)
                    for budget in (1,5):
                        mask=(ids>=points[k][budget]['cut'] if model=='new' else
                              arr>old[k]['points'][str(budget/100)]['threshold'])
                        mask_image(mask,f'{key}{budget}.png')
                        row['spro'][key+str(budget)]=[min(1.,np.count_nonzero(mask[ch.bool_array])/ch.get_saturation_area()) for ch in gt.channels]
        rows.append(row)
    assert len(rows)==len(list((ROOT/'data/mvtec_loco'/c/'test/logical_anomalies').glob('*.png')))
    refs=read_csv(folder(c)/'diagnosis/region_differences.csv')
    lookup={r['image']:r for r in rows}
    for ref in refs:
        for k in ('A','B'):
            assert abs(lookup[ref['image']]['spro']['old'+k+'1'][int(ref['channel'])]-float(ref['spro_'+k]))<1e-7
    for k,threshold in [('A',meta['threshold']),('B',read_csv(RESULT/c/'B_metrics.csv')[0]['threshold'])]:
        assert abs(points[k][1]['threshold']-float(threshold))<1e-7
    return dict(rows=rows,name=CATS[c],epoch=meta['epoch'],points={
        **{'old'+k:{b:old[k]['points'][str(b/100)] for b in (1,5)} for k in ('A','B')},
        **{'new'+k:points[k] for k in ('A','B')}})


def write_page(data):
    metrics = read_csv(RESULT/'metrics.csv')
    for item in metrics:
        cat = item['category']
        archive = folder(cat)
        original = json.loads((archive/'spro_results.json').read_text(encoding='utf-8'))['variants']
        group = data[cat]
        group['au'] = {}
        for variant in ('A', 'B'):
            for kind in ('logical', 'structural'):
                group['au']['old'+variant+'_'+kind] = original[variant][kind+'_au_spro']
                group['au']['new'+variant+'_'+kind] = float(item[variant+'_'+kind])
        scores = {Path(r['image_path']).name: float(r['score_A']) for r in read_csv(archive/'scores.csv')
                  if r['defect_type'] == 'logical_anomalies'}
        assert scores.keys() == {r['image'] for r in group['rows']}
        for row in group['rows']:
            row['originalScore'] = scores[row['image']]
    page=(ROOT/'ab_union_page.html').read_text(encoding='utf-8').replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    tmp=VIEW/'index.new.html'
    tmp.write_text(page,encoding='utf-8')
    tmp.replace(VIEW/'index.html')


def main():
    meta=read_csv(ROOT/'saved_results/occurrence_union_test/best_of_two/metrics.csv')
    data={}
    for item in meta:
        cat=item['category']
        data[cat]=build_category(cat,item)
        print(cat,len(data[cat]['rows']),flush=True)
    write_page(data)


if __name__=='__main__':
    main()
