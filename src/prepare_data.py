from pathlib import Path
import concurrent.futures, hashlib, io, json, time, zipfile
import numpy as np
import pandas as pd
import requests
from PIL import Image
from scipy.fft import dctn

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
DATA.mkdir(exist_ok=True)
BASE='https://isic-archive.s3.amazonaws.com/challenges/2017/'
SPECS={
 'train':('ISIC-2017_Training_Part3_GroundTruth.csv','ISIC-2017_Training_Part1_GroundTruth.zip'),
 'validation':('ISIC-2017_Validation_Part3_GroundTruth.csv','ISIC-2017_Validation_Part1_GroundTruth.zip'),
 'test':('ISIC-2017_Test_v2_Part3_GroundTruth.csv','ISIC-2017_Test_v2_Part1_GroundTruth.zip')}

def download(url,path):
    if path.exists(): return
    for attempt in range(4):
        try:
            r=requests.get(url,timeout=90);r.raise_for_status()
            path.write_bytes(r.content);return
        except Exception:
            if attempt==3: raise
            time.sleep(attempt+1)

def prepare_data(size=224):
    cache=DATA/f'isic2017_{size}.npz'
    manifest_path=DATA/'manifest.csv'
    if cache.exists() and manifest_path.exists():
        print('Using validated image/mask cache:',cache,flush=True)
        return
    rows=[]; masks={}
    for split,(csvname,zipname) in SPECS.items():
        download(BASE+csvname,DATA/csvname)
        download(BASE+zipname,DATA/zipname)
        df=pd.read_csv(DATA/csvname)
        with zipfile.ZipFile(DATA/zipname) as z:
            names={Path(n).name.split('_segmentation')[0]:n for n in z.namelist() if n.lower().endswith('.png')}
            for row in df.itertuples(index=False):
                image_id=row.image_id
                mask=Image.open(io.BytesIO(z.read(names[image_id]))).convert('L')
                masks[image_id]=np.array(mask.resize((size,size),Image.Resampling.NEAREST))>127
                label=1 if row.melanoma else (2 if row.seborrheic_keratosis else 0)
                rows.append({'image_id':image_id,'official_split':split,'label':label,'mask_width':mask.width,'mask_height':mask.height})
    manifest=pd.DataFrame(rows)
    assert manifest.image_id.is_unique
    thumbdir=DATA/'thumbnails';thumbdir.mkdir(exist_ok=True)
    def get_image(row):
        url=f'https://isic-archive.s3.us-east-1.amazonaws.com/thumbnails/{row.image_id}_thumbnail.jpg'
        path=thumbdir/f'{row.image_id}.jpg'
        download(url,path)
        raw=path.read_bytes();im=Image.open(io.BytesIO(raw)).convert('RGB')
        # Archive thumbnails preserve aspect ratio. Check against the native mask.
        aspect_error=abs(im.width/im.height-row.mask_width/row.mask_height)
        if aspect_error > .025:
            raise ValueError(f'Image/mask aspect mismatch: {row.image_id} {im.size} vs {(row.mask_width,row.mask_height)}')
        arr=np.array(im.resize((size,size),Image.Resampling.BILINEAR))
        gray=np.array(im.convert('L').resize((32,32),Image.Resampling.BILINEAR),dtype=float)
        dc=dctn(gray,type=2,norm='ortho')[:8,:8].ravel()[1:]
        phash=np.packbits(dc>np.median(dc)).tobytes().hex()
        return arr,hashlib.sha256(raw).hexdigest(),hashlib.sha256(arr.tobytes()).hexdigest(),phash,url,im.width,im.height
    t=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        values=[]
        for i,value in enumerate(ex.map(get_image,manifest.itertuples(index=False))):
            values.append(value)
            if (i+1)%250==0: print(f'Downloaded {i+1}/{len(manifest)} images; {time.perf_counter()-t:.1f}s',flush=True)
    X=np.stack([x[0] for x in values]);Y=np.stack([masks[x] for x in manifest.image_id])
    for col,k in [('sha256_source',1),('sha256_resized',2),('phash',3),('image_url',4),('thumbnail_width',5),('thumbnail_height',6)]:
        manifest[col]=[v[k] for v in values]
    manifest['mask_area']=Y.mean(axis=(1,2))
    # Cross-split exact duplicate exclusion; preserve official test over validation over train.
    priority={'test':0,'validation':1,'train':2}
    ordered=manifest.assign(priority=manifest.official_split.map(priority)).sort_values(['priority','image_id'])
    keep=~ordered.duplicated('sha256_resized',keep='first')
    manifest['include']=False
    manifest.loc[ordered.index[keep],'include']=True
    # Report very similar pHashes for human audit. Similarity is not proof of duplication.
    h=np.array([int(v,16) for v in manifest.phash],dtype=np.uint64)
    pairs=[]
    for i in range(len(h)):
        dist=np.array([int(v).bit_count() for v in (h[i+1:] ^ h[i])])
        for rel in np.flatnonzero(dist<=4):
            j=i+1+rel
            pairs.append({'id_a':manifest.image_id.iloc[i],'id_b':manifest.image_id.iloc[j],
                          'split_a':manifest.official_split.iloc[i],'split_b':manifest.official_split.iloc[j],
                          'hamming':int(dist[rel])})
    pd.DataFrame(pairs,columns=['id_a','id_b','split_a','split_b','hamming']).to_csv(DATA/'phash_candidates.csv',index=False)
    # Conservatively quarantine all non-test members of cross-official-split near-duplicate groups.
    for pair in pairs:
        if pair['split_a']!=pair['split_b']:
            for side in ('a','b'):
                if pair[f'split_{side}']!='test':
                    manifest.loc[manifest.image_id==pair[f'id_{side}'],'include']=False
    manifest.to_csv(manifest_path,index=False)
    np.savez_compressed(cache,images=X,masks=Y,labels=manifest.label.to_numpy())
    provenance={'dataset':'ISIC 2017','image_source':'Official ISIC Archive thumbnail_256 derivatives',
        'input_size':[size,size],'resampling_images':'bilinear','resampling_masks':'nearest',
        'download_seconds':time.perf_counter()-t,'n_downloaded':len(manifest),
        'n_included_preliminary':int(manifest.include.sum()),'exact_duplicate_exclusion':True,
        'cross_official_split_phash_quarantine':'Hamming <= 4, 63-bit DCT hash; candidate similarity only',
        'patient_ids_available':False,'clinical_generalization_tested':False,
        'sources':[BASE+c for c,z in SPECS.values()]+[BASE+z for c,z in SPECS.values()],
        'source_file_sha256':{name:hashlib.sha256((DATA/name).read_bytes()).hexdigest() for pair in SPECS.values() for name in pair}}
    (DATA/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(manifest.groupby(['official_split','include','label']).size(),flush=True)
    print('Saved',cache,flush=True)

if __name__=='__main__': prepare_data()
