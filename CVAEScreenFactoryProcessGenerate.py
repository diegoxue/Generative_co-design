# -*- coding: utf-8 -*-


# import cv2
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
# from Functions_comp import *
from sklearn.preprocessing import MinMaxScaler, StandardScaler

np.random.seed(42)  
random.seed(42)  
torch.manual_seed(42)  
torch.cuda.manual_seed(42)  
torch.backends.cudnn.deterministic = True  
torch.backends.cudnn.benchmark = False  

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
root = 'E://CVAE_optim//model_CVAE//'

random.seed(123)  # 设置随机种子为固定值

sns.set(color_codes=True)

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)


class CVAE(nn.Module):
    def __init__(self):
        super(CVAE, self).__init__()
        
        # encoder
        self.encoder = nn.Sequential(
                        nn.Linear(12, 64),
                        nn.ReLU(),
                        
                        nn.Linear(64, 32),
                        nn.ReLU(),
                        )
                        
        self.fc11 = nn.Linear(32,8)
        self.fc12 = nn.Linear(32,8)
        
        # decoder
        self.decoder = nn.Sequential(
                        nn.Linear(8+9, 32),
                        nn.ReLU(),
                        
                        nn.Linear(32, 64),
                        nn.ReLU(),
                       
                        nn.Linear(64, 3),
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
        return x_recon, z, mu, logvar


def loss_fn(recon_x,x, mu, logvar):
    reconstruction_loss = F.mse_loss(recon_x, x, reduction='mean')

    kl_divergence = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    
    return reconstruction_loss + 0.001*kl_divergence,reconstruction_loss,kl_divergence

def discretize(x, steps):
    n_dims = 3 
    if x.dim() == 1:
        x = x.unsqueeze(0)
    
    for i in range(n_dims):
        if i == 1:  
            x[..., i] = torch.clamp(x[..., i], 298, 1274)
            discrete_param = torch.arange(298, 1274, 25)
            
            distances = torch.abs(x[..., i].unsqueeze(1) - discrete_param)
            
            nearest_indices = torch.argmin(distances, dim=1)
            x[..., i] = discrete_param[nearest_indices]
        else:
            if i == 0:  
                x[..., i] = torch.clamp(x[..., i], 0, 100)
            elif i == 2:  
                x[..., i] = torch.clamp(x[..., i], 0, 24*60)
            
            step = steps[i]
            x[..., i] = torch.round(x[..., i] / step) * step
    return x

import torch
from torch.distributions.normal import Normal

def same_seeds(seed): #fix np & torch seed to the same.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

#%% Data loading, params - here you can play around with all different combinations of paramters to reduce the total loss. You can visualize your training history just to see how good your chosen set of hyperparameters performs 
same_seeds(42) #seed equals to 1

params = {
    'num_epoch' : 100,
    'batch_size' : 10,
    # 'lr' : 5e-4,
    'lr' : 3e-3,
    'weight_decay' : 0.0,
    'sigma' : 8.0,
    'MMD_lambda' : 1e-4,
    'model_name' : 'CVAE_v1_comp',
} # for WAE training


class AlloyDataset():
    def __init__(self, data_norm):
        self.data = data_norm
        
        self.parameters = data_norm[:, :3]  
        self.performance = data_norm[:, 3:]  
        print(self.parameters.shape)
        
        self.param_scaler = StandardScaler()
        self.parameters_scaled = self.param_scaler.fit_transform(self.parameters)
        
        self.perf_scaler = StandardScaler()
        self.performance_scaled = self.perf_scaler.fit_transform(self.performance)
        
        self.parameters_tensor = torch.tensor(self.parameters_scaled.astype(np.float32))
        self.performance_tensor = torch.tensor(self.performance_scaled.astype(np.float32))

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.parameters_tensor[idx], self.performance_tensor[idx]


# file_path = 'TNCH_dataset_0119_before.xlsx'
file_path = 'TNCH_dataset_0120_after2.xlsx'
data = pd.read_excel(file_path)
datapc = data.values
data_norm = datapc[2:,1:]
print(data_norm.shape)
# data_norm[:,5] = data_norm[:,5]/100
data_norm[:,2] = data_norm[:,2]*60
dataset = AlloyDataset(data_norm)
dataloader = DataLoader(dataset, batch_size=params['batch_size'], shuffle=True)


#%%train the CWAE
model = CVAE().to(device) # initialize the model,inputsize=224
optimizer = Adam(model.parameters(), lr = params['lr'], weight_decay = params['weight_decay']) # optimizer
# optimizer = torch.optim.ProjectedGradientDescent(model.parameters(), lr=0.01, eps=1e-6, constraint=constant_sum_constraint)

def train_CVAE(model, optimizer, dataloader, params):
    model_name = params['model_name']
    num_epoch = params['num_epoch']
    sigma = params['sigma'] # assuming the latent space follows Gaussian
    MMD_lambda = params['MMD_lambda'] #WAE distance (maximum mean discrepancy)

    folder_dir = os.path.join(root, model_name) # a folder to save models
    if not os.path.isdir(folder_dir):
        os.mkdir(folder_dir)
        # os.makedirs(folder_dir)
    train_loss = []
    rm_loss = []
    klm_loss = []
    ctm_loss = []
    
    for epoch in range(num_epoch):
        start_time = time.time()
        total_loss = [] #save for plot, recon loss+MMD
        recon_loss = [] # binary cross entropy
        kl_loss = []
        # ct_loss = []
        # total_MMD = [] #maximum mean discrepancy
        
        for i, (data,label) in enumerate(dataloader):
            # print(data)
            x = data.to(device)
            y = label.to(device)
            
            model.train() # model goes to train mode
            recon_x, zl, mu, logvar = model(x,y) # latent space is Z_tilde
            
            # loss = loss_fn(recon_x, x, mu, logvar)
            t_loss,re_loss,kle_loss = loss_fn(recon_x, x, mu, logvar)
            
            optimizer.zero_grad()
            t_loss.backward()
            
            total_loss.append(t_loss.item())
            recon_loss.append(re_loss.item())
            kl_loss.append(kle_loss.item())
            optimizer.step()

        avg_loss = sum(total_loss)/len(total_loss)
        avg_recon = sum(recon_loss)/len(recon_loss)
        avg_kl = sum(kl_loss)/len(kl_loss)
        train_loss.append(avg_loss)
        rm_loss.append(avg_recon)
        klm_loss.append(avg_kl)

        # save the model every 5 epoches
        if (epoch+1) % 10 == 0:
            print('[{:03}/{:03}] loss: {:.6f} time: {:.3f} sec'.format(\
                                        epoch+1, num_epoch, \
                                        avg_loss, \
                                        time.time() - start_time))
            save_model_dir = str(model_name + "_{}.pth".format(epoch+1))
            torch.save(model.state_dict(), os.path.join(folder_dir, save_model_dir))
    return train_loss,rm_loss,klm_loss  #,ctm_loss

loss_, rm_loss,klm_loss = train_CVAE(model, optimizer, dataloader, params)
loss = np.vstack((loss_, rm_loss,klm_loss))
loss_csv = pd.DataFrame(loss)
loss_csv.to_csv('E:\\CVAE_optim\\loss-0119.csv',index=False)
loss_csv.head()
plt.figure()
sns.set_style('ticks')
plt.plot(range(len(loss_)),loss_)
plt.show()


def comp_gen(model):
    # steps = [2.5,5,5]
    steps = [1,5,1.5]
    with torch.no_grad():
        c0 = np.array([48.9,44.1,6.6,0.4,15.7,20.4,14.5,3.17,1])

        c0_scaled = dataset.perf_scaler.transform(c0.reshape(1, -1))
        print(c0_scaled.shape)
        
        c = torch.FloatTensor(c0_scaled)
        comp_recon1 = np.zeros((100,3))
        for i in range(100):
            sample = torch.randn(1,8).to(device)
            sampleg = model._decode(sample, c).cpu()
            generated_comp = sampleg[:,0:sampleg.shape[-1]]
            # print(generated_comp.shape)

            generated_comp_np = generated_comp.detach().cpu().numpy()
            generated_comp_original = dataset.param_scaler.inverse_transform(generated_comp_np)
            
            generated_comp_tensor = torch.tensor(generated_comp_original, dtype=torch.float32)
            
            x_sample_original = discretize(generated_comp_tensor, steps)
            x_sample_original_np = x_sample_original.numpy()
            
            x_sample_original_np[:, 1] = np.clip(x_sample_original_np[:, 1], 298, 1274)
            
            comp_recon1[i,:] = x_sample_original_np
            
            comp_recon1[i,2] = round(comp_recon1[i,2]/60, 1)
            
        vae_comp = pd.DataFrame(comp_recon1)
        vae_comp.to_csv('E:\\CVAE_optim\\result0119\\target_process_after2.csv',index=False)
        vae_comp.head()
        return comp_recon1


## ---------------------------------------------------
## 成分筛选
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
import xgboost as xgb
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score

np.random.seed(0)

def comp_screen(x_predict,phase_path):
    df = pd.read_excel(phase_path)

    if df.isnull().values.any():
        print('NaN existing')
    else:
        print('NaN not existing')

    datap = df.values  #(45,13)
    print(datap.shape)
    datapc = datap[2:,1:]
  
    num_dsc = datapc.shape[0]
    indices = np.arange(num_dsc)
    x_train, x_test, y_train, y_test, idx1, idx2 = train_test_split(datapc[:,:7], datapc[:,7:], indices, test_size=0.1, shuffle = True)#, random_state=42)

    X = x_train
    y = y_train
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y)
    X_test_scaled = scaler_X.transform(x_test)
    x_predict_scaled = scaler_X.transform(x_predict)
    
    model_xgbr = xgb.XGBRegressor(
        max_depth=8, 
        learning_rate=0.05, 
        n_estimators=100, 
        objective='reg:squarederror', 
        booster='gbtree',
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0
    )
    multi_xgbr = MultiOutputRegressor(model_xgbr)
    multi_xgbr.fit(X_scaled, y_scaled)
    y_hat_xgbr_scaled = multi_xgbr.predict(X_test_scaled)
    y_hat_xgbr = scaler_y.inverse_transform(y_hat_xgbr_scaled)
    y_train_xgbr = multi_xgbr.predict(X)
    
    # y_pred = multi_xgbr.predict(x_predict)
    y_predt = multi_xgbr.predict(x_predict_scaled)
    y_pred = scaler_y.inverse_transform(y_predt)
    phase_feat = pd.DataFrame(y_pred)
    phase_feat.to_csv('E:\\CVAE_optim\\result0119\\target_property_after2.csv',index=False)
    phase_feat.head()
    return phase_feat


num_samples_needed = 10  
num_samples_found = 0  
comp_process_pha = np.empty((0, 11))
phase_path = 'E:\\CVAE_optim\\TNCH_dataset_new_28.xlsx'
samples_pro = comp_gen(model)
comp_g = np.array([48.9,44.1,6.6,0.4])
array_2d = np.tile(comp_g, (100, 1))
samples = np.concatenate((array_2d, samples_pro), axis=1)
comp_sample = comp_screen(samples,phase_path)





