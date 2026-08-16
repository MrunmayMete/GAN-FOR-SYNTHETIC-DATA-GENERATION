import os
from torch.utils.data import Dataset
from PIL import Image
from torchvision.transforms import ToTensor, Normalize, Compose, Resize, RandomHorizontalFlip, RandomVerticalFlip, ColorJitter, RandomRotation
import matplotlib.pyplot as plt
# import zipfile


# def unzip(zip_file):
#     with zipfile.ZipFile(zip_file, 'r') as zip_ref:
#         zip_ref.extractall()

# zip_file = '/content/drive/MyDrive/brain_tumor_dataset.zip' """---------> file path from uploaded dataset on the website """ 


# dir = unzip(zip_file)

def load(dir=dir):

    # Define dataset class with data augmentation
    class CustomDataset(Dataset):
        def __init__(self, root_dir, transform=None):
            self.root_dir = root_dir
            self.transform = transform
            self.images = [img for img in os.listdir(root_dir) if img.endswith(".jpg")]

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img_path = os.path.join(self.root_dir, self.images[idx])
            _image = Image.open(img_path).convert('L')  # convert image to grayscale

            # Apply data augmentation
            if self.transform:
                _image = self.transform(_image)

            # Normalize the image to [-1, 1]
            _image = Normalize(mean=(0.5,), std=(0.5,))(_image)

            # Extract label from image filename
            label = self.images[idx].split('_')[0]  # assuming the format is 'label_anything.jpg'

            return _image, label
        
    def generate_images(root_dir):
        dataset = CustomDataset(root_dir=root_dir, transform=transform)

    # Initialize dataset with data augmentation
    transform = Compose([
        Resize((128, 128)),
        RandomHorizontalFlip(),
        RandomVerticalFlip(),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        RandomRotation(10),
        ToTensor()
    ])
    dataset = CustomDataset(root_dir=dir, transform=transform)

    # Plot original images
    plt.figure(figsize=(10, 10))
    for i in range(25):
        sample_image, _ = dataset[i]
        plt.subplot(5, 5, i+1)
        plt.imshow(sample_image[0], cmap='gray')
        plt.axis('off')
    plt.show()
