"""Download official Qwen2.5-0.5B-Instruct files to the local ignored model directory."""
from pathlib import Path
import hashlib,json,subprocess
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
FILES=json.loads((HERE/'qwen25.json').read_text())
MODEL=HERE/'model'
def download(name):
    assert Path(name).name==name and name.endswith(('.json','.safetensors','.txt','LICENSE'))
    path=MODEL/name
    for source in ('https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct/resolve/master/',
                   'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/'):
        if not path.is_file() or path.stat().st_size!=FILES[name]['size']:
            cmd=['curl','--retry','2','-fsSL','--connect-timeout','10','--max-time','300','-o',str(path)+'.part',source+name]
            if subprocess.run(cmd).returncode:continue
            target=Path(str(path)+'.part')
        else:target=path
        h=hashlib.sha256()
        with target.open('rb') as fp:
            for block in iter(lambda:fp.read(2**20),b''):h.update(block)
        if h.hexdigest()==FILES[name]['sha256']:
            if target!=path:target.replace(path)
            print('verified',name,flush=True)
            return
    raise ValueError('download or SHA-256 mismatch: '+name)
if __name__=='__main__':
    MODEL.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(download,FILES))
