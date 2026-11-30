from pathlib import Path
import json
import ab_comparison_dashboard as d
out=d.ROOT/'ab_comparison_view'
out.mkdir(exist_ok=True)
if (d.ROOT/'saved_results/occurrence_union_ab/metrics.csv').exists():
    from build_union_ab_view import main
    main()
    raise SystemExit(0)
all_data={}
for c in d.CATS:
    target=out/c
    target.mkdir(exist_ok=True)
    rows=d.records(c); all_data[c]=rows
    for x in rows:
        dest=target/x['image']
        if not dest.exists(): dest.write_bytes(d.preview(c,x['image']))
    print(c,len(rows),flush=True)
page=d.PAGE.replace('let data=[];', 'const allData='+json.dumps(all_data,ensure_ascii=False)+';let data=[];')
page=page.replace("'/preview?cat='+encodeURIComponent(cat.value)+'&image='+encodeURIComponent(id)","encodeURIComponent(cat.value)+'/'+encodeURIComponent(id)")
page=page.replace("data=await(await fetch('/data?cat='+cat.value)).json();", "data=allData[cat.value];")
(out/'index.html').write_text(page,encoding='utf-8')
print('done',flush=True)
