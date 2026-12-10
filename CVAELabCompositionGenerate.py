# -*- coding: utf-8 -*-

import cv2
import os
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, lr_scheduler
from torch.utils.data import Dataset, DataLoader
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Ellipse
from mpl_toolkits.axes_grid1 import make_axes_locatable
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
root = 'E://CVAE_optim//model_CVAE//'

random.seed(123)  

sns.set(color_codes=True)

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)

class SumConstraint(nn.Module):
    def __init__(self, num_sum_indices=4, target_sum=100):
        super(SumConstraint, self).__init__()
        self.num_sum_indices = num_sum_indices
        self.target_sum = target_sum
        self.weight = nn.Parameter(torch.Tensor(num_sum_indices))

    def forward(self, x):
        slice_indices = [slice(None)] * x.ndim
        slice_indices[-1] = slice(self.num_sum_indices)
        sum_indices = x[tuple(slice_indices)]
        normed_weights = self.weight / (self.weight.norm(p=1)+1e-7)
        return torch.cat((x[..., :self.num_sum_indices] + normed_weights * (self.target_sum - sum_indices.sum(dim=-1, keepdim=True)), 
                          x[..., self.num_sum_indices:]), dim=-1)


class CVAE(nn.Module):
    def __init__(self):
        super(CVAE, self).__init__()
        
        # encoder
        self.encoder = nn.Sequential(
                        nn.Linear(11, 64),
                        nn.ReLU(),
                        nn.Linear(64, 32),
                        nn.ReLU(),
                        )
                        
        self.fc11 = nn.Linear(32,8)
        self.fc12 = nn.Linear(32,8)
        
        # decoder
        self.decoder = nn.Sequential(
                        nn.Linear(8+4, 32),
                        nn.ReLU(),
                        nn.Linear(32, 64),
                        nn.ReLU(),
                        nn.Linear(64, 7),
                        SumConstraint()
                        )
        self.apply(weights_init)
    
    def _encode(self, x, y):
        con = torch.cat((x, y), 1)
        h1 = self.encoder(con)
        m1 = self.fc11(h1)
        m2 = self.fc12(h1)
        return m1,m2
        
    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5*logvar)
            eps = torch.randn_like(std)
            zr = eps.mul(std).add_(mu)
            return zr

    def _decode(self, z, y):
        cat = torch.cat((z, y), 1)
        dec = self.decoder(cat)
        x_recon = dec.clone()
        return x_recon

    def forward(self, x, y):
        mu, logvar = self._encode(x,y)
        z = self.reparameterize(mu, logvar)
        x_recon = self._decode(z,y)
        
        sum_4 = torch.sum(x_recon[:,:4],dim=1,keepdim = True)
        x_recon[:,:4] *= (100/sum_4)
        return x_recon, mu, logvar


def constant_sum_constraint(x):
    sum_x = x[:, :4].sum(dim=1)
    target_sum = torch.ones_like(sum_x) * 100
    diff = sum_x - target_sum
    
    constraint_loss1 = torch.clamp(torch.sum(x[:, 1:3], dim=1) - 51.5, min=0).sum() + \
                      torch.clamp(49 - torch.sum(x[:, 1:3], dim=1), min=0).sum()
    
    constraint_loss2 = torch.clamp(torch.sum(x[:, 2:4], dim=1) - 10, min=0).sum()

    hf = x[:, 3]

    hf_dist = torch.min(torch.stack([
        1*torch.abs(hf),
        torch.abs(hf - 2),
        torch.abs(hf - 4)
    ], dim=1), dim=1)[0]
    hf_loss = torch.mean(hf_dist)

    return torch.mean(diff ** 2)+torch.sum(torch.relu(-x))+ constraint_loss1 + constraint_loss2 + 0.5 * hf_loss


def loss_fn(recon_x,x, mu, logvar):
    # reconstruction_loss = F.mse_loss(recon_x, x, reduction='mean')
    reconstruction_loss = F.mse_loss(recon_x[:, :3], x[:, :3], reduction='mean') + \
                      1 * F.mse_loss(recon_x[:, 3], x[:, 3], reduction='mean') + \
                      F.mse_loss(recon_x[:, 4:], x[:, 4:], reduction='mean')
    
    constraint_loss = constant_sum_constraint(recon_x)
    kl_divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return reconstruction_loss + kl_divergence + 1*constraint_loss

def discretize(x, steps):
    n_dims = 7
    for i in range(n_dims-3, n_dims):
        if i == n_dims-2:
            discrete_param = torch.arange(298, 1274, 25)
            x[..., i] = discrete_param[(discrete_param - x[..., i]).abs().argmin()]
        else:
            x[..., i] = torch.round(x[..., i] / steps[i-(n_dims-3)]) * steps[i-(n_dims-3)]
    
    hf = x[..., 3]
    prob = torch.rand(hf.shape, device=hf.device)
    hf = torch.where(prob < 0.6, torch.tensor(0.0, device=hf.device), hf)       # 60%概率为0
    # hf = torch.where((prob >= 0.7) & (prob < 0.94), torch.tensor(2.0, device=hf.device), hf)  # 24%概率为2
    # hf = torch.where(prob >= 0.94, torch.tensor(4.0, device=hf.device), hf)      # 6%概率为4
    x[..., 3] = hf
    
    return x

def same_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

same_seeds(1)

params = {
    'num_epoch' : 1000,
    'batch_size' : 10,
    'lr' : 3e-3,
    'weight_decay' : 0.0,
    'sigma' : 8.0,
    'MMD_lambda' : 1e-4,
    'model_name' : 'CVAE_v1_comp',
}


class AlloyDataset():
    def __init__(self, data_norm):
        self.data = data_norm
        self.parameters = data_norm[:, :7]
        self.performance = data_norm[:, 7:]
        print(self.parameters.shape)
        
        self.parameters_tensor = torch.tensor(self.parameters.astype(np.float32))
        self.performance_tensor = torch.tensor(self.performance.astype(np.float32))

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.parameters_tensor[idx], self.performance_tensor[idx]


file_path = 'TNCH_dataset_lab.xlsx'
data = pd.read_excel(file_path)
datapc = data.values
data_norm = datapc[2:,1:]
print(data_norm.shape)
data_norm[:,6] = data_norm[:,6]*60
dataset = AlloyDataset(data_norm)
dataloader = DataLoader(dataset, batch_size=params['batch_size'], shuffle=True)


model = CVAE().to(device)
optimizer = Adam(model.parameters(), lr = params['lr'], weight_decay = params['weight_decay'])

def train_CVAE(model, optimizer, dataloader, params):
    model_name = params['model_name']
    num_epoch = params['num_epoch']
    sigma = params['sigma']
    MMD_lambda = params['MMD_lambda']

    folder_dir = os.path.join(root, model_name)
    if not os.path.isdir(folder_dir):
        os.mkdir(folder_dir)
    train_loss = []
    
    for epoch in range(num_epoch):
        start_time = time.time()
        total_loss = []
        
        for i, (data,label) in enumerate(dataloader):
            x = data.to(device)
            y = label.to(device)
            
            model.train()
            recon_x, mu, logvar = model(x,y)
            
            loss = loss_fn(recon_x, x, mu, logvar)
            
            optimizer.zero_grad()
            loss.backward()
            
            total_loss.append(loss.item())
            optimizer.step()

        avg_loss = sum(total_loss)/len(total_loss)
        train_loss.append(avg_loss)

        if (epoch+1) % 10 == 0:
            print('[{:03}/{:03}] loss: {:.6f} time: {:.3f} sec'.format(\
                                        epoch+1, num_epoch, \
                                        avg_loss, \
                                        time.time() - start_time))
            save_model_dir = str(model_name + "_{}.pth".format(epoch+1))
            torch.save(model.state_dict(), os.path.join(folder_dir, save_model_dir))
    return train_loss

loss_=train_CVAE(model, optimizer, dataloader, params)
plt.figure()
sns.set_style('ticks')
plt.plot(range(len(loss_)),loss_)
plt.show()


def generate_all_data(model, dataset, num_per_target=100):
    
    steps = [2.5, 5, 5]
    all_results = []  # store generated data 
    
    all_targets = dataset.performance_tensor
    num_targets = len(all_targets)
    print(f"find {num_targets} targeted property, {num_per_target} data...")
    
    with torch.no_grad():
        model.eval() 
        for target_idx in range(num_targets):
            
            target = all_targets[target_idx].unsqueeze(0).to(device)  
            generated_data = np.zeros((num_per_target, 7))  
            
            for i in range(num_per_target):
                
                sample = torch.randn(1, 8).to(device)
                generated_params = model._decode(sample, target).cpu()
                
                x_sample = discretize(generated_params, steps)
                params_np = x_sample.detach().cpu().numpy()[0]  # 转换为numpy数组
                
                sum_4 = np.sum(params_np[:4])
                if sum_4 != 0:
                    params_np[:4] *= (100 / sum_4)
                
                params_np[params_np < 0] = 0
                
                params_np = np.round(params_np, 1)
                
                params_np[6] = np.round(params_np[6]/60,1)
                
                generated_data[i] = params_np
            
            all_results.append(generated_data)
    
    all_data = np.vstack(all_results)

    columns = [f'param_{i+1}' for i in range(7)]  
    df = pd.DataFrame(all_data, columns=columns)
    
    output_path = 'E:\\CVAE_optim\\result0102\\generated_parameters_1000_10.csv'
    df.to_csv(output_path, index=False)
    
    return df


latest_model_path = os.path.join(root, params['model_name'], f"{params['model_name']}_{params['num_epoch']}.pth")
if os.path.exists(latest_model_path):
    model.load_state_dict(torch.load(latest_model_path))
    print(f"loading the best model: {latest_model_path}")

# generating and storing data 
generated_df = generate_all_data(model, dataset, num_per_target=1000)