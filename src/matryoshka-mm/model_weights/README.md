(a) download pretrained models

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="mucai/llava-v1.5-7b-m3", local_dir="m3-llava-v1.5-7b")
snapshot_download(repo_id="mucai/llava-next-vicuna-7b-m3", local_dir="m3-llava-next-7b")
```

(c) save `mm_projector.bin`

```bash
python save_mm_adapter.py --model_path 'llava-v1.5-vicuna-7b-m3' --output 'm3-llava-v1.5-7b/mm_projector.bin'
python save_mm_adapter.py --model_path 'llava-next-vicuna-7b-m3' --output 'm3-llava-next-7b/mm_projector.bin'
```