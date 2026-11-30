"""Reviewer 2.2: source-only matched alpha selection. Run from rip-current root.
Uses existing interpolation/calibration/evaluation scripts without editing them.
Pilot, validation, select, transfer are separate stages. Local trusted checkpoints only.
"""
import argparse, csv, hashlib, json, math, os, shutil, statistics, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone

SEEDS = (42,43,44,45,46)
GRID = tuple(range(10,100,10))
METRICS = ('recall','f2','miou')
OLD = Path('reviewer_interpolation/full_seeds42_46')
ANCHOR = Path('trained_models/segformer_b2_local.pth')
TRAIN = Path('data_local/train_local/images')
TEST_IMAGES = Path('data_local/test_local/rip_vis_val_images/images')
TEST_MASKS = Path('data_local/test_local/rip_vis_val_images/masks')
HF = Path('segformer-b2-local')
EXT = {'.jpg','.jpeg','.png','.bmp'}
BN_COMMAND = "import runpy, torch; torch.manual_seed(0); runpy.run_path('bn_recalibrate.py', run_name='__main__')"


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def write_json(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True),encoding='utf-8'); tmp.replace(p)


def load_json(p): return json.loads(p.read_text(encoding='utf-8'))

def require(cond,msg):
    if not cond: raise RuntimeError(msg)


def inventory(p, count):
    require(p.is_dir(),f'Missing directory: {p}')
    names=sorted(x.name for x in p.iterdir() if x.is_file() and x.suffix.lower() in EXT)
    require(len(names)==count,f'{p}: expected {count} images, got {len(names)}')
    require(len(set(names))==count,f'Duplicate names: {p}')
    return names


def read_scores(p,n,expected=None):
    with p.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    require(len(rows)==n,f'{p}: expected {n} rows, got {len(rows)}')
    names=[r['image'] for r in rows]
    require(len(set(names))==n,f'{p}: duplicate image names')
    if expected is not None: require(set(names)==set(expected),f'{p}: image list differs')
    for r in rows:
        for m in METRICS:
            v=float(r[m]); require(math.isfinite(v) and 0<=v<=1,f'{p}: invalid {m}')
    return {r['image']:{m:float(r[m]) for m in METRICS} for r in rows}


def means(rows): return {m:statistics.fmean(r[m] for r in rows.values()) for m in METRICS}

def write_csv(p,rows):
    require(bool(rows),f'No rows for {p}')
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def run(*cmd, env=None):
    print('RUN:', ' '.join(map(str,cmd)),flush=True)
    subprocess.run([str(x) for x in cmd],check=True,env=env)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['preflight','pilot','validation','select','transfer'],required=True)
    ap.add_argument('--val-images',type=Path,required=True)
    ap.add_argument('--val-masks',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=Path('reviewer_validation_fairness/core_v1'))
    ap.add_argument('--extra-parents',type=Path,help='CSV arm,seed,checkpoint. Every extra arm must have all five seeds.')
    args=ap.parse_args(); out=args.out.resolve()
    require(Path.cwd().drive.lower()==out.drive.lower(),'Use project drive for outputs')
    # Do not accept transfer paths as source validation.
    require(args.val_images.resolve()!=TEST_IMAGES.resolve() and args.val_masks.resolve()!=TEST_MASKS.resolve(),'Source validation cannot be RipVIS')
    require(args.val_images.resolve()!=TRAIN.resolve(),'Source validation cannot be calibration training images')
    vn=inventory(args.val_images,6513); vm=inventory(args.val_masks,6513)
    require({Path(x).stem for x in vn}=={Path(x).stem for x in vm},'Validation image/mask stems differ: verify evaluator naming convention before proceeding')
    tn=inventory(TRAIN,26049)
    old=load_json(OLD/'manifest.json')
    require(old['seeds']==list(SEEDS) and old['bn_batch_size']==8 and old['bn_batches']==400 and old['bn_seed']==0,'Unexpected original protocol')
    require(sha(ANCHOR)==old['anchor']['sha256'],'Anchor hash differs')
    scripts=['wise_ft_interpolate.py','bn_recalibrate.py','evaluate_test_set.py','dual_branch_segformer.py']
    for s in scripts: require(sha(s)==old['scripts'][s],f'Original script hash differs: {s}')
    require(sha(HF/'pytorch_model.bin')==next(iter(old['hf_model_weights'].values())),'HF model hash differs')
    require(sha(HF/'config.json')==next(v for k,v in old['scripts'].items() if k.endswith('config.json')),'HF config hash differs')
    # Parent paths use the verified manifest names, not a newly trained model.
    parents={'direct':{},'sawi':{}}
    for s in SEEDS:
        for arm in parents:
            item=old['parents'][str(s)][arm]
            p=Path(item['path']); require(p.is_file(),f'Missing original parent: {p}')
            require(sha(p)==item['sha256'],f'Parent hash differs: {p}'); parents[arm][s]=p.resolve()
    if args.extra_parents:
        with args.extra_parents.open(newline='',encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                arm=row['arm']; seed=int(row['seed']); p=Path(row['checkpoint']).resolve()
                require(arm not in ('direct','sawi','anchor') and arm.replace('_','').isalnum(),f'Invalid extra arm {arm}')
                require(seed in SEEDS and p.is_file(),f'Invalid extra parent: {row}')
                require(seed not in parents.setdefault(arm,{}),f'Duplicate extra parent: {row}')
                parents[arm][seed]=p
        for arm, ps in parents.items(): require(set(ps)==set(SEEDS),f'{arm}: needs all five seeds')
    import torch, transformers, albumentations, scipy, numpy
    require(torch.cuda.is_available(),'CUDA unavailable')
    require(torch.__version__==old['torch'] and torch.version.cuda==old['cuda'],'PyTorch/CUDA differs from original control')
    require(torch.cuda.get_device_name(0)==old['gpu'],'GPU differs from original control')
    # Check both historical calibration sampling and current image inventory.
    cal=Path('reviewer_bn_control/full_seeds42_46/calibration_images.txt')
    calhash=cal.with_name('calibration_sha256.txt')
    names=cal.read_text(encoding='utf-8').splitlines()
    require(len(names)==len(set(names))==3200 and set(names)<=set(tn),'Invalid calibration inventory')
    require(hashlib.sha256('\n'.join(names).encode()).hexdigest()==calhash.read_text().strip(),'Calibration image hash differs')
    # Reproduce the original sampler independently; no image decoding or source-file writes.
    import itertools
    ordered_paths=sorted(p for p in TRAIN.iterdir() if p.suffix.lower() in EXT)
    gen=torch.Generator().manual_seed(0)
    loader=torch.utils.data.DataLoader(list(range(len(ordered_paths))),batch_size=8,shuffle=True,num_workers=2,pin_memory=True,drop_last=True,generator=gen)
    sampled=[ordered_paths[i].name for b in itertools.islice(iter(loader),400) for i in b.tolist()]
    require(sampled==names,'Current BS8 calibration sequence differs from saved BN control')
    # Inventory hashes cover names, not image bytes.
    reuse={'anchor':OLD/'models/anchor_matched_bn/model.pth'}
    def label(arm,s,a): return f'{arm}_a{a:03d}_seed{s}'
    for s in SEEDS:
        reuse[label('direct',s,100)]=OLD/f'models/endpoint_matched_bn_seed{s}/model.pth'
        reuse[label('sawi',s,100)]=OLD/f'models/dense_matched_bn_seed{s}/model.pth'
        for arm in ('direct','sawi'):
            for a in (10,70):
                lab=label(arm,s,a)
                reuse[lab]=OLD/f'models/{lab}/segformer_b2_wise_a{a:03d}.pth'
    for lab,p in reuse.items():
        require(p.is_file(),f'Missing matched checkpoint: {p}')
        historical = ('anchor_matched_bn' if lab=='anchor' else lab.replace('direct_a100','endpoint_matched_bn').replace('sawi_a100','dense_matched_bn'))
        require((OLD/'ripvis'/f'{historical}.done').is_file(),f'Missing original marker: {historical}')
    config={'seeds':list(SEEDS),'grid_percent':list(GRID),'rules':{'primary':'smallest interior alpha with mean validation mIoU > matched anchor and nominal two-sided Wilcoxon p < .05 on seed-averaged per-image scores; fallback anchor','secondary':'maximum mean validation F2 among nine interior points, tie smaller alpha'},'bn':{'batch_size':8,'batches':400,'seed':0},'val_images':str(args.val_images.resolve()),'val_masks':str(args.val_masks.resolve()),'val_names_hash':digest(vn),'val_mask_names_hash':digest(vm),'train_names_hash':digest(tn),'calibration_names_sha256':calhash.read_text().strip(),'old_manifest_sha256':sha(OLD/'manifest.json'),'anchor_sha256':sha(ANCHOR),'scripts':{s:sha(s) for s in scripts},'runner_sha256':sha(Path(__file__)),'parents':{a:{str(s):{'path':str(p),'sha256':sha(p)} for s,p in ps.items()} for a,ps in parents.items()},'reused':{l:{'path':str(p.resolve()),'sha256':sha(p)} for l,p in reuse.items()},'environment':{'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'transformers':transformers.__version__,'albumentations':albumentations.__version__,'scipy':scipy.__version__,'numpy':numpy.__version__}}
    out.mkdir(parents=True,exist_ok=True); manifest=out/'manifest.json'
    if manifest.exists(): require(load_json(manifest)==config,'Input manifest changed: stop; use new output directory after review')
    else: write_json(manifest,config)
    models=out/'models'; val=out/'validation'; transfer=out/'ripvis'
    val.mkdir(exist_ok=True); models.mkdir(exist_ok=True)
    def checkpoint(arm,s,a):
        if a==0: return reuse['anchor']
        lab=label(arm,s,a)
        if lab in reuse: return reuse[lab]
        work=models/lab; work.mkdir(exist_ok=True)
        p=work/'model.pth' if a==100 else work/f'segformer_b2_wise_a{a:03d}.pth'
        marker=work/'checkpoint.json'
        if marker.exists():
            require(p.is_file() and load_json(marker)['sha256']==sha(p),f'Checkpoint changed: {p}')
            return p
        require(shutil.disk_usage(out).free>2*1024**3,'Less than 2 GiB free: stop safely')
        if a==100: shutil.copyfile(parents[arm][s],p)
        else: run(sys.executable,'wise_ft_interpolate.py','--anchor',ANCHOR,'--finetuned',parents[arm][s],'--outdir',work,'--alphas',f'{a/100:.2f}')
        require(p.is_file(),f'Expected checkpoint missing: {p}')
        run(sys.executable,'-c',BN_COMMAND,'--wise-dir',work,'--pattern',p.name,'--train-images',TRAIN,'--batches',400,'--batch-size',8,'--seed',0,'--force')
        write_json(marker,{'sha256':sha(p)})
        return p
    def evaluate(lab,p,folder,im,ma,n,expected):
        folder.mkdir(exist_ok=True)
        c=folder/f'{lab}_per_image.csv'; marker=folder/f'{lab}.done.json'
        if marker.exists():
            d=load_json(marker); require(d=={'csv_sha256':sha(c),'checkpoint_sha256':sha(p)},f'Stale result: {lab}')
            return read_scores(c,n,expected)
        env=dict(os.environ,EVAL_IMAGES=str(im.resolve()),EVAL_MASKS=str(ma.resolve()),EVAL_RESULTS=str(folder.resolve()))
        run(sys.executable,'evaluate_test_set.py','--family','segformer','--checkpoint',p,'--segformer-path',HF,'--label',lab,env=env)
        result=read_scores(c,n,expected)
        write_json(marker,{'csv_sha256':sha(c),'checkpoint_sha256':sha(p)})
        return result
    # Pilot verifies evaluator actually consumes source paths; compare to validation filenames.
    # If evaluator reports stems rather than filenames, stop and inspect before editing.
    expected=vn
    if args.stage=='preflight':
        new=5*len(parents)*10-20-10  # 10 candidates per seed (nine interior + parent)
        print('Source images:',len(vn),'arms:',list(parents),'validation evaluations:',1+50*len(parents))
        print('New generated checkpoints:',new,'free GiB:',shutil.disk_usage(out).free/1024**3)
        print('Manifest:',manifest); return
    if args.stage=='pilot':
        evaluate('anchor',reuse['anchor'],val,args.val_images,args.val_masks,6513,expected)
        evaluate(label('sawi',42,10),checkpoint('sawi',42,10),val,args.val_images,args.val_masks,6513,expected)
        print('Pilot passed: confirm logged source image and mask paths and metric definitions'); return
    if args.stage=='validation':
        evaluate('anchor',reuse['anchor'],val,args.val_images,args.val_masks,6513,expected)
        for arm in parents:
            for s in SEEDS:
                for a in (*GRID,100):
                    evaluate(label(arm,s,a),checkpoint(arm,s,a),val,args.val_images,args.val_masks,6513,expected)
        print('Source-only grid complete. Run --stage select before any new transfer evaluation.'); return
    def verified_val(lab,p):
        c=val/f'{lab}_per_image.csv'; marker=val/f'{lab}.done.json'
        require(marker.is_file(),f'Incomplete source evaluation: {lab}')
        require(load_json(marker)=={'csv_sha256':sha(c),'checkpoint_sha256':sha(p)},f'Stale validation result: {lab}')
        return read_scores(c,6513,expected)
    def existing_checkpoint(arm,s,a):
        if a==0: return reuse['anchor']
        lab=label(arm,s,a)
        if lab in reuse: return reuse[lab]
        work=models/lab; p=work/('model.pth' if a==100 else f'segformer_b2_wise_a{a:03d}.pth')
        require(p.is_file() and (work/'checkpoint.json').is_file() and load_json(work/'checkpoint.json')['sha256']==sha(p),f'Missing or changed generated checkpoint: {p}')
        return p
    lock_path=out/'selection_lock.json'
    if args.stage=='select':
        from scipy.stats import wilcoxon
        anchor=verified_val('anchor',reuse['anchor']); base=means(anchor)
        source_hashes={'anchor':sha(val/'anchor_per_image.csv')}; rows=[]; choices={}
        for arm in parents:
            group=[]
            for a in (*GRID,100):
                rr=[]
                for s in SEEDS:
                    lab=label(arm,s,a); result=verified_val(lab,existing_checkpoint(arm,s,a)); rr.append(result)
                    source_hashes[lab]=sha(val/f'{lab}_per_image.csv')
                mm={m:statistics.fmean(means(r)[m] for r in rr) for m in METRICS}
                diffs=[statistics.fmean(r[n]['miou'] for r in rr)-anchor[n]['miou'] for n in expected]
                p=float(wilcoxon(diffs,alternative='two-sided').pvalue) if any(d!=0 for d in diffs) else 1.0
                qualifies=bool(a in GRID and mm['miou']>base['miou'] and p<.05)
                row={'arm':arm,'alpha':a/100,**mm,'delta_val_miou_pp':100*(mm['miou']-base['miou']),'nominal_wilcoxon_p':p,'primary_qualifies':qualifies}
                rows.append(row); group.append((a,row))
            primary=next((a for a,r in group if r['primary_qualifies']),0)
            secondary=max(((a,r) for a,r in group if a in GRID),key=lambda ar:(ar[1]['f2'],-ar[0]))[0]
            choices[arm]={'primary':primary,'secondary':secondary}
        lock={'manifest_sha256':sha(manifest),'validation_csv_hashes':source_hashes,'choices_percent':choices,'anchor_validation':base,'rules':config['rules']}
        if lock_path.exists(): require(load_json(lock_path)==lock,'Existing selection lock differs; stop')
        else: write_json(lock_path,lock)
        write_csv(out/'validation_grid.csv',rows)
        print(json.dumps(choices,indent=2)); print('Selection locked:',lock_path); return
    require(lock_path.is_file(),'Run source-only selection first')
    lock=load_json(lock_path); require(lock['manifest_sha256']==sha(manifest),'Lock manifest differs')
    for lab,h in lock['validation_csv_hashes'].items(): require(sha(val/f'{lab}_per_image.csv')==h,f'Validation changed: {lab}')
    # New transfer evaluation only after frozen source selection. Do not select from these scores.
    expected_test=inventory(TEST_IMAGES,4349); inventory(TEST_MASKS,4349)
    records=[]
    for arm,rules in lock['choices_percent'].items():
        for rule,a in rules.items():
            for s in SEEDS:
                lab='anchor' if a==0 else label(arm,s,a)
                p=existing_checkpoint(arm,s,a)
                # Re-evaluate selected models in isolated output (no dependence on prior transfer CSVs).
                scores=means(evaluate(lab,p,transfer,TEST_IMAGES,TEST_MASKS,4349,expected_test))
                records.append({'arm':arm,'rule':rule,'seed':s,'alpha':a/100,**scores})
    write_csv(out/'selected_transfer_per_run.csv',records)
    refs=[{'arm':'anchor','seed':'','alpha':0.0,**means(evaluate('anchor',reuse['anchor'],transfer,TEST_IMAGES,TEST_MASKS,4349,expected_test))}]
    for arm in parents:
        for s in SEEDS:
            lab=label(arm,s,100); p=existing_checkpoint(arm,s,100)
            refs.append({'arm':arm,'seed':s,'alpha':1.0,**means(evaluate(lab,p,transfer,TEST_IMAGES,TEST_MASKS,4349,expected_test))})
    write_csv(out/'reference_transfer_per_run.csv',refs)
    summary=[]; pairs=[]
    for arm in parents:
        for rule in ('primary','secondary'):
            rr=[r for r in records if r['arm']==arm and r['rule']==rule]
            for m in METRICS:
                vs=[r[m] for r in rr]; summary.append({'arm':arm,'rule':rule,'alpha':rr[0]['alpha'],'metric':m,'n_runs':len(vs),'mean':statistics.fmean(vs),'range_pp':100*(max(vs)-min(vs)),'sd_pp':100*statistics.stdev(vs),'shared_anchor_fallback':rr[0]['alpha']==0})
    from scipy.stats import t
    for arm in parents:
        if arm=='sawi': continue
        for rule in ('primary','secondary'):
            aa={r['seed']:r for r in records if r['arm']=='sawi' and r['rule']==rule}; bb={r['seed']:r for r in records if r['arm']==arm and r['rule']==rule}
            for m in METRICS:
                vs=[100*(aa[s][m]-bb[s][m]) for s in SEEDS]; mu=statistics.fmean(vs); h=t.ppf(.975,4)*statistics.stdev(vs)/math.sqrt(5)
                pairs.append({'contrast':f'sawi - {arm}','rule':rule,'metric':m,'n_seed_slots':5,'mean_pp':mu,'ci95_lo_pp':mu-h,'ci95_hi_pp':mu+h,'anchor_fallback':aa[42]['alpha']==0 or bb[42]['alpha']==0})
    write_csv(out/'selected_transfer_summary.csv',summary); write_csv(out/'selected_paired_effects.csv',pairs)
    print('Complete. Results:',out)

if __name__=='__main__': main()
