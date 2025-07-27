(a) download pretrained models

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="HuanjinYao/DenseConnector-v1.5-7B", local_dir="dc-llava-v1.5-7b")
snapshot_download(repo_id="HuanjinYao/DenseConnector-v1.5-13B", local_dir="dc-llava-v1.5-13b")
```

(c) save `mm_projector.bin`

```bash
python save_mm_adapter.py --model_path 'dc-llava-v1.5-7b' --output 'dc-llava-v1.5-7b/mm_projector.bin'
python save_mm_adapter.py --model_path 'dc-llava-v1.5-13b' --output 'dc-llava-v1.5-13b/mm_projector.bin'
```