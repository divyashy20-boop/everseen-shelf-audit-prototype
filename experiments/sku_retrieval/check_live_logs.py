"""Read the documented Kaggle web log endpoint using the CLI's managed session."""
from pathlib import Path
import time
import sys

from kaggle.api.kaggle_api_extended import KaggleApi

api=KaggleApi(); api.authenticate()
slug=sys.argv[1] if len(sys.argv)>1 else 'ps1-real-sku-retrieval-20261001'
target=Path(f'runs/sku-retrieval/{slug}-web-live.log')
with api.build_kaggle_client() as client:
    http=client._http_client; http._init_session()
    url=f'https://www.kaggle.com/api/v1/kernels/logs/stream/divyashkigf/{slug}'
    try:
        with http._session.get(url,stream=True,auth=http._session.auth,timeout=20) as response:
            print('HTTP',response.status_code,'content_type',response.headers.get('Content-Type'))
            response.raise_for_status()
            started=time.perf_counter()
            with target.open('w',encoding='utf-8') as output:
                for line in response.iter_lines(decode_unicode=True):
                    if line:
                        if isinstance(line,bytes): line=line.decode('utf-8',errors='replace')
                        output.write(line+'\n'); output.flush()
                    if time.perf_counter()-started>25: break
    except Exception as error:
        print(type(error).__name__,str(error))
