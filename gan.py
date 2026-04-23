import torch
import torch.nn as nn 
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import torch.utils.data.dataloader
import matplotlib.pyplot as plt

device = 'cuda' if torch.cuda.is_available() else 'cpu'

latent_dim = 64
batch_size = 64
lr = 2e-4
epochs = 10

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((.5,),(.5,))
])

dataset = torchvision.datasets.MNIST(
      root='./data',           # where to save it
      train=True,              # use training split
      download=True,           # download if not present
      transform=transform      # apply our transform
)

loader = torch.utils.data.DataLoader(
      dataset,
      batch_size=batch_size,
      shuffle=True
)

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1= nn.Linear(latent_dim,256*7*7)
        self.net = nn.Sequential(
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256,128,kernel_size=4,stride=2,padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128,64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64,1,kernel_size=3,stride=1,padding=1),
            nn.Tanh()
        )
    def forward(self, z):
        z = self.layer1(z)
        z = z.view(-1,256,7,7)
        h = self.net(z)
        return h
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,64,kernel_size=3,stride=2,padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64,128,kernel_size=3,stride=2,padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(.2),
            nn.Conv2d(128,256,kernel_size=3,stride=2,padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256,1,kernel_size=4,stride=1,padding=0)
        )
    def forward(self, x):
        logit = self.net(x)
        logit = logit.view(-1,1)
        return logit

G = Generator().to(device)
D = Discriminator().to(device)
opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5,.999))
opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5,.999))
critereon = nn.BCEWithLogitsLoss()

step = 0
for epoch in range(epochs):
    for real_images,_ in loader:
        real_images = real_images.to(device)
        B = real_images.shape[0]
        real_labels = torch.ones(B,1,device=device)
        d_real_logits = D(real_images)
        d_real_loss = critereon(d_real_logits, real_labels)
        z = torch.randn(B, latent_dim, device=device)
        fake_images = G(z)
        d_fake_logits = D(fake_images.detach())
        fake_labels = torch.zeros(B,1,device=device)
        d_fake_loss = critereon(d_fake_logits, fake_labels)
        d_loss = d_real_loss+d_fake_loss
        opt_D.zero_grad()
        d_loss.backward()
        opt_D.step()
        z = torch.randn(B,latent_dim,device=device)
        fake_images = G(z)
        g_logits = D(fake_images)
        g_loss = critereon(g_logits, real_labels)
        opt_G.zero_grad()
        g_loss.backward()
        opt_G.step()
        if step % 500 == 0:
            print(f"epoch {epoch} d_loss={d_loss.item():.4f} g_loss={g_loss.item():.4f}")
        step+=1
G.eval()                                                # put G in inference mode
with torch.no_grad():                                   # don't track gradients
    z = torch.randn(16, latent_dim, device=device)
    fakes = G(z).cpu().numpy()                          # (16, 28, 28) numpy array

fig, axes = plt.subplots(4, 4, figsize=(6, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(fakes[i,0], cmap='gray')
    ax.axis('off')
plt.show()