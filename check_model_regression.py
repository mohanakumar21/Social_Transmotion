import logging
import sys

import torch

import model_jta_pooled as old
import model_pooled as new

ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
config = ckpt["config"]
config["DEVICE"] = "cuda:0" if torch.cuda.is_available() else "cpu"
logger = logging.getLogger("regression")

m_old = old.create_model(config, logger)
m_old.load_state_dict(ckpt["model"])
m_new = new.create_model(config, logger)
print("loading the trained weights into the generalized model:", m_new.load_state_dict(ckpt["model"]))

m_old.eval()
m_new.eval()
torch.manual_seed(0)
B, N, in_F, J, K = 4, 11, 9, 47, 4
x = torch.randn(B, in_F, N * J, K, device=config["DEVICE"])
pad = torch.zeros(B, N, device=config["DEVICE"])
with torch.no_grad():
    y_old = m_old(x, pad)
    y_new = m_new(x, pad)
print("max absolute difference between the two outputs:", float((y_old - y_new).abs().max()))