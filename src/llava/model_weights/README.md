(a) download pretrained models

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="liuhaotian/llava-v1.5-7b", local_dir="llava-v1.5-7b")
snapshot_download(repo_id="liuhaotian/llava-v1.5-13b", local_dir="llava-v1.5-13b")
snapshot_download(repo_id="liuhaotian/llava-v1.6-vicuna-7b", local_dir="llava-next-vicuna-7b")
snapshot_download(repo_id="liuhaotian/llava-v1.6-vicuna-13b", local_dir="llava-next-vicuna-13b")
```


(b) save `mm_projector.bin`

```bash
python save_mm_adapter.py --model_path 'llava-v1.5-7b' --output 'llava-v1.5-7b/mm_projector.bin' --hidden_size 4096
python save_mm_adapter.py --model_path 'llava-v1.5-13b' --output 'llava-v1.5-13b/mm_projector.bin' --hidden_size 5120
python save_mm_adapter.py --model_path 'llava-next-vicuna-7b' --output 'llava-next-vicuna-7b/mm_projector.bin' --hidden_size 4096
python save_mm_adapter.py --model_path 'llava-next-vicuna-13b' --output 'llava-next-vicuna-13b/mm_projector.bin' --hidden_size 5120
```