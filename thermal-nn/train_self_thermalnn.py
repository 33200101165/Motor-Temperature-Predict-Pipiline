from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless runs
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn import Parameter as TorchParam
from torch import Tensor
from typing import List, Tuple
path_to_csv = Path().cwd() / "data" / "input" / "leedrive_train_ROM2_dataset.csv"
data = pd.read_csv(path_to_csv)
data = data.astype(float)
target_cols = ["winding","pm","yoke","tooth"]

temperature_cols = target_cols + ["HWJ_inletTemp","Vent_inletTemp"]
test_profiles = [21, 25, 29]
train_profiles = [p for p in data.profile_id.unique() if p not in test_profiles]
profile_sizes = data.groupby("profile_id").agg("size")

# normalize
non_temperature_cols = [c for c in data if c not in temperature_cols + ["profile_id"]]
print("Non-temperature columns:", non_temperature_cols)
data.loc[:, temperature_cols] /= 200.0  
data.loc[:, non_temperature_cols] /= data.loc[:, non_temperature_cols].abs().max(axis=0)


input_cols = [c for c in data.columns if c not in target_cols]
device = torch.device("cpu")

# Rearrange features: keep only coolTemp as external input (remove torque, speed, etc.)
input_cols = [c for c in data.columns if c not in target_cols + ["profile_id"]]
data = data.loc[:, input_cols + ["profile_id"] + target_cols]
device = torch.device("cpu")

def generate_tensor(profiles_list):
    """Returns profiles of the data set in a coherent 3D tensor with
    time-major shape (T, B, F) where
    T : Maximum profile length
    B : Batch size = Amount of profiles
    F : Amount of input features.

    Also returns a likewise-shaped sample_weights tensor, which zeros out post-padded zeros for use
    in the cost function (i.e., it acts as masking tensor)"""
    tensor = np.full(
        (profile_sizes[profiles_list].max(), len(profiles_list), data.shape[1] - 1),
        np.nan,
    )
    for i, (pid, df) in enumerate(
        data.loc[data.profile_id.isin(profiles_list), :].groupby("profile_id")
    ):
        assert pid in profiles_list, f"PID is not in {profiles_list}!"
        tensor[: len(df), i, :] = df.drop(columns="profile_id").to_numpy()
    sample_weights = 1 - np.isnan(tensor[:, :, 0])
    tensor = np.nan_to_num(tensor).astype(np.float32)
    tensor = torch.from_numpy(tensor).to(device)
    sample_weights = torch.from_numpy(sample_weights).to(device)
    return tensor, sample_weights
train_tensor, train_sample_weights = generate_tensor(train_profiles)
test_tensor, test_sample_weights = generate_tensor(test_profiles)

class DiffEqLayer(nn.Module):
    """This class is a container for the computation logic in each step.
    This layer could be used for any 'cell', also RNNs, LSTMs or GRUs."""

    def __init__(self, cell, *cell_args):
        super().__init__()
        self.cell = cell(*cell_args)

    def forward(self, input: Tensor, state: Tensor) -> Tuple[Tensor, Tensor]:
        inputs = input.unbind(0)
        outputs = torch.jit.annotate(List[Tensor], [])
        for i in range(len(inputs)):
            out, state = self.cell(inputs[i], state)
            outputs += [out]
        return torch.stack(outputs), state


class TNNCell(nn.Module):
    """The main TNN logic. Here, the sub-NNs are initialized as well as the constant learnable
    thermal capacitances. The forward function houses the LPTN ODE discretized with the explicit Euler method
    """

    def __init__(self):
        super().__init__()
        self.sample_time = 5  # in s
        self.output_size = len(target_cols)
        self.caps = TorchParam(torch.Tensor(self.output_size).to(device))
        nn.init.normal_(
            self.caps, mean=-9.2, std=0.5
        )  # hand-picked init mean, might be application-dependent
        n_temps = len(temperature_cols)  # number of temperatures (targets and input)
        n_conds = int(0.5 * n_temps * (n_temps - 1))  # number of thermal conductances
        # conductance net sub-NN
        self.conductance_net = nn.Sequential(
            nn.Linear(len(input_cols) + self.output_size, n_conds), 
            nn.Sigmoid()
        )
        # populate adjacency matrix. It is used for indexing the conductance sub-NN output
        self.adj_mat = np.zeros((n_temps, n_temps), dtype=int)
        adj_idx_arr = np.ones_like(self.adj_mat)
        triu_idx = np.triu_indices(n_temps, 1)
        adj_idx_arr = adj_idx_arr[triu_idx].ravel()
        self.adj_mat[triu_idx] = np.cumsum(adj_idx_arr) - 1
        self.adj_mat += self.adj_mat.T
        self.adj_mat = torch.from_numpy(self.adj_mat[: self.output_size, :]).type(
            torch.int64
        )  # crop
        self.n_temps = n_temps

        # power loss sub-NN
        self.ploss = nn.Sequential(
            nn.Linear(len(input_cols) + self.output_size, 16),
            nn.Tanh(),
            nn.Linear(16, self.output_size),
        )

        self.temp_idcs = [i for i, x in enumerate(input_cols) if x in temperature_cols]
        self.nontemp_idcs = [
            i
            for i, x in enumerate(input_cols)
            if x not in temperature_cols + ["profile_id"]
        ]

    def forward(self, inp: Tensor, hidden: Tensor) -> Tuple[Tensor, Tensor]:
        prev_out = hidden
        temps = torch.cat([prev_out, inp[:, self.temp_idcs]], dim=1)
        sub_nn_inp = torch.cat([inp, prev_out], dim=1)
        conducts = torch.abs(self.conductance_net(sub_nn_inp))
        power_loss = torch.abs(self.ploss(sub_nn_inp))
        temp_diffs = torch.sum(
            (temps.unsqueeze(1) - prev_out.unsqueeze(-1)) * conducts[:, self.adj_mat],
            dim=-1,
        )
        out = prev_out + self.sample_time * torch.exp(self.caps) * (
            temp_diffs + power_loss
        )
        return prev_out, torch.clip(out, -1, 5)

# model paths
mdl_path = Path.cwd() / 'data' / 'models'
mdl_path.mkdir(exist_ok=True, parents=True)
mdl_file_path = mdl_path / 'tnn_jit_torch.pt'

# Check if trained model exists; skip training if so
if mdl_file_path.exists():
    print(f"Found existing model at {mdl_file_path}, skipping training.")
    model = torch.jit.load(str(mdl_file_path))
    model.eval()
else:
    model = torch.jit.script(DiffEqLayer(TNNCell).to(device))
    loss_func = nn.MSELoss(reduction="none")
    opt = optim.Adam(model.parameters(), lr=1e-3)
    n_epochs = 1000
    tbptt_size = 512

    n_batches = np.ceil(train_tensor.shape[0] / tbptt_size).astype(int)
    with tqdm(desc="Training", total=n_epochs) as pbar:
        for epoch in range(n_epochs):
            # first state is ground truth temperature data
            hidden = train_tensor[0, :, -len(target_cols) :]

            # propagate batch-wise through data set
            for i in range(n_batches):
                model.zero_grad()
                output, hidden = model(
                    train_tensor[
                        i * tbptt_size : (i + 1) * tbptt_size, :, : len(input_cols)
                    ],
                    hidden.detach(),
                )
                loss = loss_func(
                    output,
                    train_tensor[
                        i * tbptt_size : (i + 1) * tbptt_size, :, -len(target_cols) :
                    ],
                )
                # sample_weighting
                loss = (
                    (
                        loss
                        * train_sample_weights[
                            i * tbptt_size : (i + 1) * tbptt_size, :, None
                        ]
                        / train_sample_weights[
                            i * tbptt_size : (i + 1) * tbptt_size, :
                        ].sum()
                    )
                    .sum()
                    .mean()
                )
                loss.backward()
                opt.step()

            # reduce learning rate
            if epoch == 75:
                for group in opt.param_groups:
                    group["lr"] *= 0.5
            pbar.update()
            pbar.set_postfix_str(f"loss: {loss.item():.2e}")

    model.save(str(mdl_file_path))
    print(f"Model saved to: {mdl_file_path}")
    # reload
    model = torch.jit.load(str(mdl_file_path))
    model.eval()

# evaluate against test set
with torch.no_grad():
    pred, hidden = model(
        test_tensor[:, :, : len(input_cols)], test_tensor[0, :, -len(target_cols) :]
    )
    pred = pred.cpu().numpy() * 200  # denormalize

# 添加 squeeze=False，强制 axes 为二维数组，即使只有 1 行或 1 列
fig, axes = plt.subplots(len(test_profiles), len(target_cols), figsize=(20, 10), squeeze=False)

for i, (pid, y_test) in enumerate(
    data.loc[data.profile_id.isin(test_profiles), target_cols + ["profile_id"]].groupby(
        "profile_id"
    )
): 
    y_test_targets = y_test[target_cols].copy()
    y_test_targets *= 200  
    
    # 预测值已经在外面乘过200了，这里直接切片即可
    profile_pred = pred[: len(y_test_targets), i, :]
    
    for j, col in enumerate(target_cols):
        ax = axes[i, j]
        
        # 转换为 numpy 数组进行计算，避免 pandas 索引不对齐问题
        y_true_col = y_test_targets[col].reset_index(drop=True).to_numpy()
        y_pred_col = profile_pred[:, j]
        
        ax.plot(y_true_col, color="tab:green", label="Ground truth")
        ax.plot(y_pred_col, color="tab:blue", label="Prediction")
        
        # 计算误差指标
        mse_val = ((y_pred_col - y_true_col)**2).sum() / len(y_pred_col)
        max_abs_val = np.abs(y_pred_col - y_true_col).max()
        
        ax.text(x=0.5, y=0.8, s=f"MSE: {mse_val:.3f} K²\nmax.abs.: {max_abs_val:.1f} K", transform=ax.transAxes)
        
        if j == 0:
            ax.set_ylabel(f"Profile {pid}\n Temp. in °C")
            if i == 0:
                ax.legend()
        if i == len(test_profiles) - 1:
            ax.set_xlabel(f"Iters")
        elif i == 0:
            ax.set_title(col)

plt.tight_layout()

# 保存结果图片
fig_path = Path.cwd() / 'data' / 'figures'
fig_path.mkdir(exist_ok=True, parents=True)
fig.savefig(fig_path / 'test_results.png', dpi=150, bbox_inches='tight')
print(f"Figure saved to: {fig_path / 'test_results.png'}")

plt.show()

