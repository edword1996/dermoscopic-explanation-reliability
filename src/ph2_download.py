"""Acquire the exact publicly accessible PH2 copy used for this frozen study."""
from pathlib import Path
import hashlib,urllib.request,zipfile

URL='https://www.kaggle.com/api/v1/datasets/download/spacesurfer/ph2-dataset'
SHA256='1896ba3a0d86f486c1241296a0b2768c19ed1a58674954aed3bf6e67e00122a6'

def download_ph2(data_root):
    data_root=Path(data_root);destination=data_root/'ph2_acquisition';destination.mkdir(parents=True,exist_ok=True)
    archive=destination/'kaggle_public.zip'
    if not archive.exists():
        temporary=archive.with_suffix('.tmp')
        with urllib.request.urlopen(URL,timeout=60) as response,temporary.open('wb') as output:
            while True:
                chunk=response.read(1024*1024)
                if not chunk:break
                output.write(chunk)
        assert hashlib.sha256(temporary.read_bytes()).hexdigest()==SHA256,'PH2 archive changed; inspect it before evaluation.'
        temporary.replace(archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==SHA256
    root=destination/'extracted';root.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():assert (root/name).resolve().is_relative_to(root.resolve()),'Unsafe ZIP path'
        z.extractall(root)
    return root/'PH2Dataset'
