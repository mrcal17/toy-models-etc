import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

device = 'cuda' if torch.cuda.is_available() else 'cpu'

T = 1000
betas = torch.linspace(.0001, .02,steps=T).to(device=device)
alphas = (1-betas).to(device=device)
alpha_bar = torch.cumprod(alphas,dim=0).to(device=device)
batch_size = 64
lr = 1e-4
epochs = 200
time_dim = 256

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,),(0.5,))
])

dataset = torchvision.datasets.MNIST(
    root='./data',           # where to save it
    train=True,              # use training split
    download=True,           # download if not present
    transform=transform      # apply our transform
)

loader = torch.utils.data.DataLoader(
    dataset,
    batch_size = batch_size,
    shuffle = True
)

class DenoisingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = nn.Conv2d(1,64,kernel_size=3,padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.down2= nn.Conv2d(64, 128, kernel_size=3,padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.down3 = nn.Conv2d(128,256,kernel_size=3,padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.up1=nn.ConvTranspose2d(512,128,kernel_size=4,stride=2,padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.up2=nn.ConvTranspose2d(256,64,kernel_size=4,stride=2,padding=1)
        self.bn5 = nn.BatchNorm2d(64)
        self.up3=nn.Conv2d(128,1,kernel_size=3,padding=1)
        
        self.time_embed = nn.Embedding(T, time_dim)
        self.time_proj = nn.Linear(time_dim,256)
    def forward(self, x,t):
        x = self.down1(x)
        feature1 = x
        x = self.bn1(x)
        x = F.relu(x)
        x=F.max_pool2d(x,2)
        x = self.down2(x)
        feature2 = x
        x = self.bn2(x)
        x = F.relu(x)
        x =F.max_pool2d(x,2) 
        x = self.down3(x)
        feature3 = x
        x = self.bn3(x)
        x = F.relu(x)
        t = self.time_embed(t)
        t = self.time_proj(t)
        x = x+t.view(-1,256,1,1)
        x = self.up1(torch.cat([feature3, x],dim=1))
        x = self.bn4(x)
        x = F.relu(x)
        x = self.up2(torch.cat([feature2, x],dim=1))
        x = self.bn5(x)
        x = F.relu(x)
        x = self.up3(torch.cat([feature1, x],dim=1))
        return x

denoiser = DenoisingModel().to(device=device)
optimizer = torch.optim.Adam(denoiser.parameters(), lr=lr)
criterion = nn.MSELoss()

step = 0
for epoch in range(epochs):
    for images,_ in loader:
        images = images.to(device=device)
        random_timestep = torch.randint(0,T-1,(images.shape[0],),device=device)
        noise = torch.randn_like(images)
        alpha_bar_t = alpha_bar[random_timestep].view(-1,1,1,1)
        noisy = torch.sqrt(alpha_bar_t) * images + torch.sqrt(1 - alpha_bar_t) * noise
        x = denoiser(noisy,random_timestep)
        loss = criterion(x,noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 500 ==0:
            print(f"{loss.item():.4f}")
        step+=1

denoiser.eval()
with torch.no_grad():
    N=16
    x = torch.randn(N,1,28,28, device=device)
    for t in range(T-1, -1, -1):
        timestamp = torch.full((N,),t,dtype=torch.long, device=device)
        predicted_noise = denoiser(x, timestamp)
        alpha_t = alphas[t]
        beta_t = betas[t]
        alpha_bar_t = alpha_bar[t]
        z = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        x = (1/torch.sqrt(alpha_t)) * (x - (beta_t / torch.sqrt(1-alpha_bar_t)) * predicted_noise) + torch.sqrt(beta_t) * z

fakes = x.cpu().numpy()
fig, axes = plt.subplots(4, 4, figsize=(6, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(fakes[i, 0], cmap='gray')
    ax.axis('off')
plt.show()