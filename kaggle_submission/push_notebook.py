"""Save and run a private notebook with an explicit execution type; never submit to a competition."""
import argparse
import json
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('folder',type=Path)
parser.add_argument('--timeout',type=int,default=3600)
parser.add_argument('--record',type=Path,required=True)
args=parser.parse_args()
meta=json.loads((args.folder/'kernel-metadata.json').read_text())
assert meta['is_private'] is True and meta['enable_internet'] is False
notebook=json.loads((args.folder/meta['code_file']).read_text())
assert notebook['metadata']['kernelspec']['name']=='python3'
for cell in notebook['cells']:
 if isinstance(cell.get('source'),list):cell['source']=''.join(cell['source'])
 if cell['cell_type']=='code':cell['outputs']=[];cell['execution_count']=None
request=ApiSaveKernelRequest()
request.slug=meta['id'];request.new_title=meta['title']
request.text=json.dumps(notebook);request.language='python';request.kernel_type='notebook'
request.is_private=True;request.enable_internet=False;request.enable_gpu=meta.get('enable_gpu',False)
request.enable_tpu=False;request.machine_shape=meta.get('machine_shape')
request.dataset_data_sources=meta.get('dataset_sources',[])
request.competition_data_sources=meta.get('competition_sources',[])
request.kernel_data_sources=meta.get('kernel_sources',[]);request.model_data_sources=[]
request.docker_image_pinning_type=meta.get('docker_image_pinning_type')
request.docker_image=meta.get('docker_image')
request.session_timeout_seconds=args.timeout
request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
api=KaggleApi();api.authenticate()
with api.build_kaggle_client() as client:
 response=client.kernels.kernels_api_client.save_kernel(request)
record=response.to_dict()
args.record.parent.mkdir(parents=True,exist_ok=True)
args.record.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
if response.error:raise RuntimeError(response.error)
