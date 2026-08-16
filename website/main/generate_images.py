import torch.nn as nn
from torchvision.utils import save_image
import matplotlib.pyplot as plt
from train import *
# Define the generator architecture
class Generator(nn.Module):
    def __init__(self, latent_size, image_size):
        super(Generator, self).__init__()
        self.latent_size = latent_size
        self.image_size = image_size

        self.model = nn.Sequential(
            nn.Linear(latent_size, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2048),
            nn.ReLU(),
            nn.Linear(2048, image_size),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)

# Load the generator model
dir_2 = r'C:\Users\mrunm\OneDrive\Desktop\Major_Project_Code\generator_(1).ckpt'
generator = Generator(latent_size, image_size)
generator.load_state_dict(torch.load(dir_2))
generator.eval()

# Create directory to save generated images
os.makedirs('generated_images', exist_ok=True)

# Generate and save images
num_images = 100  # Number of images to generate
latent_size = 100  # Size of the latent vector

# Generate random latent vectors
latent_vectors = torch.randn(num_images, latent_size)

# Generate images from latent vectors
with torch.no_grad():
    generated_images = generator(latent_vectors)

# Reshape generated images to 2D and convert to the range [0, 1]
generated_images = generated_images.view(num_images, 1, 128, 128)  # Assuming image_size is 128x128
generated_images = (generated_images + 1) / 2  # Scale to [0, 1] range

# Save generated images
for i in range(num_images):
    save_image(generated_images[i], f'generated_images/generated_image_{i}.png')

# Show generated images one by one
for i in range(num_images):
    image_path = f'generated_images/generated_image_{i}.png'
    image = plt.imread(image_path)
    plt.imshow(image, cmap='gray')
    plt.title(f'Generated Image {i+1}')
    plt.axis('off')
    plt.show()
