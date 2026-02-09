#!/usr/bin/env python3
"""
PyTorch ACGAN for NIST Handwritten Character Generation
Generates 28x28 images of handwritten characters from x classes (configurable)
"""

import os
import random
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# ============================================================
# CONFIGURATION
# ============================================================
DATASET_PATH = "NIST"  # Root folder with 47 class folders
NO_OF_CLASSES = 10  # Set this to x (number of classes to use)
LATENT_DIM = 100
IMG_SIZE = 28
CHANNELS = 1
BATCH_SIZE = 64
EPOCHS = 200
LEARNING_RATE_G = 0.0002
LEARNING_RATE_D = 0.0002
BETA1 = 0.5
BETA2 = 0.999
CHECKPOINT_DIR = "checkpoints_acgan"
RESULT_DIR = "results_acgan"
SAMPLE_INTERVAL = 5
CHECKPOINT_INTERVAL = 30

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================================================
# DATASET CLASS
# ============================================================
class NISTDataset(Dataset):
    """Custom dataset for NIST handwritten characters"""

    def __init__(self, dataset_path, num_classes, max_images_per_class=10000):
        self.dataset_path = dataset_path
        self.num_classes = num_classes
        self.max_images_per_class = max_images_per_class
        self.data = []
        self.labels = []

        # Get all class folders
        all_classes = sorted([d for d in os.listdir(dataset_path) 
                            if os.path.isdir(os.path.join(dataset_path, d))])

        # Select only first num_classes
        selected_classes = all_classes[:num_classes]

        print(f"Loading {num_classes} classes from dataset...")
        for class_idx, class_name in enumerate(tqdm(selected_classes)):
            class_path = os.path.join(dataset_path, class_name)
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

            # Limit images per class
            image_files = image_files[:max_images_per_class]

            for img_file in image_files:
                img_path = os.path.join(class_path, img_file)
                self.data.append(img_path)
                self.labels.append(class_idx)

        print(f"Loaded {len(self.data)} images from {num_classes} classes")

        # Transform: center crop letter, resize to 28x28, normalize
        self.transform = transforms.Compose([
            transforms.Lambda(self.center_crop_letter),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])  # Normalize to [-1, 1]
        ])

    def center_crop_letter(self, img):
        """
        Crop the center of the image to extract the letter with margin.
        Finds bounding box of non-white pixels and adds margin.
        """
        # Convert to numpy for processing
        img_array = np.array(img)

        # Find non-white pixels (assuming white background)
        # Threshold at 200 to handle slight variations
        non_white = img_array < 200

        # Find bounding box
        rows = np.any(non_white, axis=1)
        cols = np.any(non_white, axis=0)

        if not rows.any() or not cols.any():
            # If no letter found, return center crop
            return transforms.CenterCrop(min(img.size))(img)

        row_min, row_max = np.where(rows)[0][[0, -1]]
        col_min, col_max = np.where(cols)[0][[0, -1]]

        # Add margin (15% on each side)
        margin_h = int((row_max - row_min) * 0.15)
        margin_w = int((col_max - col_min) * 0.15)

        row_min = max(0, row_min - margin_h)
        row_max = min(img_array.shape[0], row_max + margin_h)
        col_min = max(0, col_min - margin_w)
        col_max = min(img_array.shape[1], col_max + margin_w)

        # Crop and convert back to PIL
        cropped = img_array[row_min:row_max, col_min:col_max]
        return Image.fromarray(cropped)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data[idx]
        label = self.labels[idx]

        # Load image as grayscale
        img = Image.open(img_path).convert('L')

        # Apply transformations
        img = self.transform(img)

        return img, label

# ============================================================
# GENERATOR
# ============================================================
class Generator(nn.Module):
    """ACGAN Generator with label embedding"""

    def __init__(self, latent_dim, num_classes, img_size, channels):
        super(Generator, self).__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.img_size = img_size
        self.channels = channels

        # Label embedding
        self.label_emb = nn.Embedding(num_classes, latent_dim)

        # Initial size after first convolution
        self.init_size = img_size // 4  # 7 for 28x28

        # FC layer to expand latent + label
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * self.init_size * self.init_size),
            nn.BatchNorm1d(128 * self.init_size * self.init_size),
            nn.ReLU(True)
        )

        # Convolutional layers
        self.conv_blocks = nn.Sequential(
            # 7x7 -> 14x14
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            # 14x14 -> 28x28
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),

            # Output layer
            nn.Conv2d(32, channels, 3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, noise, labels):
        # Combine noise with label embedding
        label_embedding = self.label_emb(labels)
        gen_input = torch.mul(noise, label_embedding)

        # Generate image
        out = self.fc(gen_input)
        out = out.view(out.shape[0], 128, self.init_size, self.init_size)
        img = self.conv_blocks(out)

        return img

# ============================================================
# DISCRIMINATOR
# ============================================================
class Discriminator(nn.Module):
    """ACGAN Discriminator with auxiliary classifier"""

    def __init__(self, num_classes, img_size, channels):
        super(Discriminator, self).__init__()
        self.num_classes = num_classes

        # Convolutional feature extractor
        self.conv_blocks = nn.Sequential(
            # 28x28 -> 14x14
            nn.Conv2d(channels, 32, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),

            # 14x14 -> 7x7
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),

            # 7x7 -> 3x3
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
        )

        # Calculate size after conv layers
        ds_size = img_size // 2 ** 3  # 3 for 28x28

        # Adversarial classifier (real/fake)
        self.adv_layer = nn.Sequential(
            nn.Linear(128 * ds_size * ds_size, 1),
            nn.Sigmoid()
        )

        # Auxiliary classifier (class prediction)
        self.aux_layer = nn.Sequential(
            nn.Linear(128 * ds_size * ds_size, num_classes),
        )

    def forward(self, img):
        features = self.conv_blocks(img)
        features = features.view(features.shape[0], -1)

        validity = self.adv_layer(features)
        label_pred = self.aux_layer(features)

        return validity, label_pred

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def save_checkpoint(epoch, generator, discriminator, g_optimizer, d_optimizer, checkpoint_dir):
    """Save model checkpoints"""
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'g_optimizer_state_dict': g_optimizer.state_dict(),
        'd_optimizer_state_dict': d_optimizer.state_dict(),
    }

    path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch:03d}.pth')
    torch.save(checkpoint, path)
    print(f"Checkpoint saved at epoch {epoch}")

def load_checkpoint(checkpoint_dir, generator, discriminator, g_optimizer, d_optimizer):
    """Load the latest checkpoint"""
    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.startswith('checkpoint_epoch_')]

    if not checkpoints:
        return 0

    latest_checkpoint = sorted(checkpoints)[-1]
    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    generator.load_state_dict(checkpoint['generator_state_dict'])
    discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
    g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
    d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])

    start_epoch = checkpoint['epoch']
    print(f"Resumed from epoch {start_epoch}")

    return start_epoch

def generate_and_save_images(generator, epoch, num_classes, result_dir, num_samples=10):
    """Generate and save sample images"""
    os.makedirs(result_dir, exist_ok=True)

    generator.eval()
    with torch.no_grad():
        # Generate one sample per class
        noise = torch.randn(num_samples, LATENT_DIM, device=device)
        labels = torch.arange(0, num_samples, device=device) % num_classes

        gen_imgs = generator(noise, labels)
        gen_imgs = gen_imgs.cpu() * 0.5 + 0.5  # Denormalize to [0, 1]

    # Plot images
    fig, axes = plt.subplots(1, num_samples, figsize=(num_samples * 2, 2))
    for i, ax in enumerate(axes):
        ax.imshow(gen_imgs[i].squeeze(), cmap='gray')
        ax.set_title(f'Class {labels[i].item()}')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, f'generated_epoch_{epoch:03d}.png'), dpi=150)
    plt.close()

    print(f"Saved sample images for epoch {epoch}")

    generator.train()

# ============================================================
# TRAINING FUNCTION
# ============================================================
def train_acgan():
    """Main training loop"""

    # Create directories
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    # Initialize dataset and dataloader
    dataset = NISTDataset(DATASET_PATH, NO_OF_CLASSES)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    # Initialize models
    generator = Generator(LATENT_DIM, NO_OF_CLASSES, IMG_SIZE, CHANNELS).to(device)
    discriminator = Discriminator(NO_OF_CLASSES, IMG_SIZE, CHANNELS).to(device)

    # Loss functions
    adversarial_loss = nn.BCELoss()
    auxiliary_loss = nn.CrossEntropyLoss()

    # Optimizers
    optimizer_G = optim.Adam(generator.parameters(), lr=LEARNING_RATE_G, betas=(BETA1, BETA2))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE_D, betas=(BETA1, BETA2))

    # Try to load checkpoint
    start_epoch = 0
    if os.path.exists(CHECKPOINT_DIR):
        start_epoch = load_checkpoint(CHECKPOINT_DIR, generator, discriminator, optimizer_G, optimizer_D)

    print(f"\n{'='*60}")
    print(f"Starting ACGAN Training")
    print(f"Classes: {NO_OF_CLASSES}, Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}")
    print(f"{'='*60}\n")

    # Training loop
    for epoch in range(start_epoch, EPOCHS):
        epoch_g_loss = 0
        epoch_d_loss = 0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for i, (imgs, labels) in enumerate(progress_bar):
            batch_size = imgs.size(0)

            # Move to device
            real_imgs = imgs.to(device)
            labels = labels.to(device)

            # Adversarial ground truths
            valid = torch.ones(batch_size, 1, device=device) * 0.9  # Label smoothing
            fake = torch.zeros(batch_size, 1, device=device) + 0.1

            # ====================================
            # Train Discriminator
            # ====================================
            optimizer_D.zero_grad()

            # Real images
            real_pred, real_aux = discriminator(real_imgs)
            d_real_loss = (adversarial_loss(real_pred, valid) + auxiliary_loss(real_aux, labels)) / 2

            # Fake images
            z = torch.randn(batch_size, LATENT_DIM, device=device)
            gen_labels = torch.randint(0, NO_OF_CLASSES, (batch_size,), device=device)
            gen_imgs = generator(z, gen_labels)

            fake_pred, fake_aux = discriminator(gen_imgs.detach())
            d_fake_loss = (adversarial_loss(fake_pred, fake) + auxiliary_loss(fake_aux, gen_labels)) / 2

            # Total discriminator loss
            d_loss = (d_real_loss + d_fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            # ====================================
            # Train Generator
            # ====================================
            optimizer_G.zero_grad()

            # Generate images
            z = torch.randn(batch_size, LATENT_DIM, device=device)
            gen_labels = torch.randint(0, NO_OF_CLASSES, (batch_size,), device=device)
            gen_imgs = generator(z, gen_labels)

            # Generator wants discriminator to think images are real and correctly classified
            validity, pred_label = discriminator(gen_imgs)
            g_loss = (adversarial_loss(validity, valid) + auxiliary_loss(pred_label, gen_labels)) / 2

            g_loss.backward()
            optimizer_G.step()

            # Track losses
            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()

            progress_bar.set_postfix({
                'G_Loss': f'{g_loss.item():.4f}',
                'D_Loss': f'{d_loss.item():.4f}'
            })

        # Average losses
        avg_g_loss = epoch_g_loss / len(dataloader)
        avg_d_loss = epoch_d_loss / len(dataloader)

        print(f"Epoch {epoch+1} completed - Avg G Loss: {avg_g_loss:.4f}, Avg D Loss: {avg_d_loss:.4f}")

        # Save sample images
        if (epoch + 1) % SAMPLE_INTERVAL == 0:
            generate_and_save_images(generator, epoch + 1, NO_OF_CLASSES, RESULT_DIR)

        # Save checkpoints
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0:
            save_checkpoint(epoch + 1, generator, discriminator, optimizer_G, optimizer_D, CHECKPOINT_DIR)

    # Save final model
    torch.save(generator.state_dict(), 'acgan_generator_final.pth')
    print("\nTraining completed! Final generator saved as 'acgan_generator_final.pth'")

    # Generate final samples
    generate_and_save_images(generator, 'final', NO_OF_CLASSES, RESULT_DIR, num_samples=NO_OF_CLASSES)

# ============================================================
# INFERENCE FUNCTION
# ============================================================
def generate_character(chr_class, num_samples=1, model_path='acgan_generator_final.pth'):
    """
    Generate characters of a specific class

    Args:
        chr_class: Integer class label (0 to NO_OF_CLASSES-1)
        num_samples: Number of images to generate
        model_path: Path to saved generator model

    Returns:
        Generated images as numpy array
    """
    # Load generator
    generator = Generator(LATENT_DIM, NO_OF_CLASSES, IMG_SIZE, CHANNELS).to(device)
    generator.load_state_dict(torch.load(model_path, map_location=device))
    generator.eval()

    with torch.no_grad():
        # Generate noise and labels
        noise = torch.randn(num_samples, LATENT_DIM, device=device)
        labels = torch.full((num_samples,), chr_class, dtype=torch.long, device=device)

        # Generate images
        gen_imgs = generator(noise, labels)
        gen_imgs = gen_imgs.cpu() * 0.5 + 0.5  # Denormalize

    return gen_imgs.numpy()

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("PyTorch ACGAN for NIST Character Generation")
    print("="*60)

    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset path '{DATASET_PATH}' not found!")
        print("Please ensure NIST dataset is available.")
        exit(1)

    try:
        # Train the ACGAN
        train_acgan()

        print("\n" + "="*60)
        print("Training completed successfully!")
        print("="*60)

        # Demo: Generate samples for each class
        print("\nGenerating sample for each class...")
        for class_idx in range(NO_OF_CLASSES):
            imgs = generate_character(class_idx, num_samples=1)
            # Save or display as needed

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Progress has been saved. Run again to resume.")
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
