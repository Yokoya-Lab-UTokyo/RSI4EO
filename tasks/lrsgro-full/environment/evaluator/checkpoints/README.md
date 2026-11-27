# Pretrained models in /opt/checkpoints/hf

One general-purpose vision-language model, in Hugging Face `transformers` format. It loads
without network access, and the same files sit at the same path when your submission is
checked and graded. **It is to be used as it is: this task is training-free.**

| Directory | Model | Size on disk | Notes |
|---|---|---|---|
| `Qwen3-VL-8B-Instruct/` | Qwen3-VL 8B | 17 GB | Needs about 18 GB of GPU memory in 16-bit precision, before activations; the starter uses it. |

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

path = "/opt/checkpoints/hf/Qwen3-VL-8B-Instruct"
processor = AutoProcessor.from_pretrained(path)
model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0").eval()
```

`nvidia-smi` shows how much memory each of your GPUs has. Large images and long prompts add
several gigabytes of activations on top of the weights. One copy of the model per GPU lets
you answer questions in parallel. Stop a process to release its memory: the self-check runs
your pipeline on the same GPUs and in the same main memory as your container.

`/app/methods/main/predict.py` is a complete example of asking a question about an image.
The model directory has its own `README.md` (the model card).
