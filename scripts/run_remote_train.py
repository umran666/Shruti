"""Runs train_and_evaluate_colab.py on shruti-contrastive Colab session with HF_TOKEN injected."""

import subprocess
import sys

import huggingface_hub

token = huggingface_hub.get_token() or ""

code = f"""
import os, sys, subprocess
os.environ['HF_TOKEN'] = {token!r}
print('Starting Colab contrastive retraining & evaluation pipeline...')
p = subprocess.Popen([sys.executable, '/content/train_and_evaluate_colab.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
p.wait()
if p.returncode != 0:
    print(f'Script exited with error code {{p.returncode}}')
    sys.exit(p.returncode)
else:
    print('Contrastive training, evaluation, plotting, and Hugging Face publish completed successfully!')
"""

cmd = ["colab", "exec", "-s", "shruti-contrastive"]
print("Sending contrastive retraining command to Colab session 'shruti-contrastive'...")
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True)
p.communicate(input=code)
sys.exit(p.returncode)
