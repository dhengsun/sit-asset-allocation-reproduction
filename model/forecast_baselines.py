import importlib
import math
from types import SimpleNamespace

import torch
from torch import nn


FORECASTERS = ("Autoformer", "DLinear", "FEDformer", "PatchTST", "iTransformer",
               "NSformer", "TimesNet", "RFormer")


class ForecastModel(nn.Module):
    def __init__(self, name: str, config: dict, assets: int, window: int, horizon: int,
                 mean, std, raw_logits: bool = False):
        super().__init__()
        if name not in FORECASTERS:
            raise ValueError(name)
        self.name, self.horizon, self.assets = name, horizon, assets
        self.raw_logits = raw_logits
        self.label_len = window // 2
        self.register_buffer("return_mean", torch.as_tensor(mean).float())
        self.register_buffer("return_std", torch.as_tensor(std).float())
        if name == "RFormer":
            from model import rformer_reference
            self.reference_module = rformer_reference
            self.sig_level, self.sig_patch = config["sig_level"], config.get("sig_patch", 10)
            if window % self.sig_patch or self.sig_patch < 2:
                raise ValueError("RFormer requires equal non-overlapping signature patches")
            args = SimpleNamespace(sparse=False, sub_len=8, q_len=1, scale_att=True,
                                   attn_pdrop=0.1, resid_pdrop=0.1, embd_pdrop=0.1,
                                   dataset="snp_returns")
            self.core = rformer_reference.DecoderTransformer(
                args, assets * self.sig_level, config["n_heads"], assets,
                config["num_layers"], config["d_model"], window // self.sig_patch,
                horizon * assets)
        else:
            fields = dict(task_name="long_term_forecast", seq_len=window, pred_len=horizon,
                          label_len=self.label_len, enc_in=assets, dec_in=assets, c_out=assets,
                          d_model=config["d_model"], d_ff=config["ff_dim"],
                          n_heads=config["n_heads"], e_layers=config["num_layers"],
                          d_layers=1, dropout=0.1, embed="timeF", freq="b", factor=1,
                          moving_avg=25, activation="gelu", num_class=1,
                          p_hidden_dims=[config.get("p_hidden", 128)] * config.get("p_layers", 2),
                          p_hidden_layers=config.get("p_layers", 2),
                          top_k=config.get("top_k", 5), num_kernels=6)
            module_name = "Nonstationary_Transformer" if name == "NSformer" else name
            module = importlib.import_module(f"model.tslib.models.{module_name}")
            self.core = module.Model(SimpleNamespace(**fields))

    def forward(self, x, x_mark, future_mark):
        if self.name == "RFormer":
            b, length, d = x.shape
            path = torch.cumsum(x, dim=1)
            patches = path.reshape(b, length // self.sig_patch, self.sig_patch, d)
            delta = patches[:, :, -1] - patches[:, :, 0]
            # Exact one-dimensional piecewise-linear signatures on cumulative path per channel.
            signature = torch.stack([delta.pow(k) / math.factorial(k)
                                     for k in range(1, self.sig_level + 1)], dim=-1)
            self.reference_module.device = x.device
            output = self.core(signature.flatten(-2)).reshape(b, self.horizon, d)
        else:
            decoder = torch.cat((x[:, -self.label_len:], torch.zeros(
                x.shape[0], self.horizon, x.shape[2], device=x.device, dtype=x.dtype)), dim=1)
            decoder_mark = torch.cat((x_mark[:, -self.label_len:], future_mark), dim=1)
            output = self.core(x, x_mark, decoder, decoder_mark)
            # Cancel the forced 60-day instance-mean add-back in TSLib models (RevIN / trend_init),
            # which injects sample-mean momentum noise into stationary daily return forecasts.
            if self.name != "DLinear":
                output = output - x.mean(dim=1, keepdim=True)
        if output.shape != (x.shape[0], self.horizon, self.assets):
            raise ValueError(f"Unexpected {self.name} output: {output.shape}")
        if self.raw_logits:
            return output
        # Train on raw return MSE; normalized coordinates are only an internal representation.
        return output * self.return_std + self.return_mean
