import logging
import torch
from model_jta_pooled import create_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("smoke")

device = "cuda:0" if torch.cuda.is_available() else "cpu"
base = {
    "DEVICE": device,
    "TRAIN": {"input_track_size": 9, "output_track_size": 12},
    "MODEL": {"type": "transmotion_pooled", "seq_len": 30, "token_num": 47, "dim_hidden": 128,
              "num_heads": 4, "num_layers_local": 6, "num_layers_global": 3,
              "dim_feedforward": 1024, "output_scale": 1},
}

model = create_model(base, logger)
B, N, in_F, J, K = 2, 3, 9, 47, 3
x = torch.randn(B, in_F, N * J, K, device=device)
padding_mask = torch.zeros(B, N, device=device)
padding_mask[1, 2] = 1.0  # pretend the last agent of scene 2 is padding

model.train()
out = model(x, padding_mask)
out.sum().backward()
print("train output shape:", tuple(out.shape), "(expect (2, 21, 1, 2))")

model.eval()
with torch.no_grad():
    out = model(x, padding_mask)
print("eval output shape: ", tuple(out.shape))

pooled_params = sum(p.numel() for p in model.parameters())
baseline_cfg = {**base, "MODEL": {**base["MODEL"], "type": "transmotion", "seq_len": 435}}
baseline = create_model(baseline_cfg, logger)
baseline_params = sum(p.numel() for p in baseline.parameters())
print(f"pooled params: {pooled_params:,} | baseline params: {baseline_params:,}")