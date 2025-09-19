import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import seaborn as sns
from collections import Counter
import cv2

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Dataset paths
BASE_DIR = os.path.join(os.getcwd(), 'Dataset')
TRAIN_DIR = os.path.join(BASE_DIR, 'Dataset\train')
VAL_DIR = os.path.join(BASE_DIR, 'Dataset\validation')
TEST_DIR = os.path.join(BASE_DIR, 'Dataset|test')

def count_images_in_folders(base_path):
    """Count images in real and fake folders"""
    counts = {}
    for split in ['train', 'validation', 'test']:
        split_path = os.path.join(base_path, split)
        if os.path.exists(split_path):
            counts[split] = {}
            for class_name in ['real', 'fake']:
                class_path = os.path.join(split_path, class_name)
                if os.path.exists(class_path):
                    counts[split][class_name] = len([f for f in os.listdir(class_path) 
                                                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                else:
                    counts[split][class_name] = 0
        else:
            counts[split] = {'real': 0, 'fake': 0}
    return counts

def plot_dataset_distribution(counts):
    """Plot dataset distribution across splits and classes"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Plot 1: Images per split
    splits = list(counts.keys())
    real_counts = [counts[split]['real'] for split in splits]
    fake_counts = [counts[split]['fake'] for split in splits]

    x = np.arange(len(splits))
    width = 0.35

    axes[0].bar(x - width/2, real_counts, width, label='Real', color='#2E8B57', alpha=0.8)
    axes[0].bar(x + width/2, fake_counts, width, label='Fake', color='#CD5C5C', alpha=0.8)

    axes[0].set_xlabel('Dataset Split')
    axes[0].set_ylabel('Number of Images')
    axes[0].set_title('Dataset Distribution by Split')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(splits)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Add value labels on bars
    for i, (real, fake) in enumerate(zip(real_counts, fake_counts)):
        axes[0].text(i - width/2, real + max(real_counts)*0.01, str(real), 
                    ha='center', va='bottom', fontweight='bold')
        axes[0].text(i + width/2, fake + max(fake_counts)*0.01, str(fake), 
                    ha='center', va='bottom', fontweight='bold')

    # Plot 2: Overall class distribution
    total_real = sum(real_counts)
    total_fake = sum(fake_counts)

    labels = ['Real', 'Fake']
    sizes = [total_real, total_fake]
    colors = ['#2E8B57', '#CD5C5C']
    explode = (0.05, 0.05)

    axes[1].pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
               shadow=True, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
    axes[1].set_title('Overall Class Distribution')

    plt.tight_layout()
    plt.savefig('dataset_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

    return total_real, total_fake

def analyze_image_properties(data_dir, max_samples=500):
    """Analyze image properties like dimensions, file sizes, etc."""
    properties = {
        'widths': [], 'heights': [], 'file_sizes': [], 
        'aspect_ratios': [], 'classes': []
    }

    for class_name in ['real', 'fake']:
        class_path = os.path.join(data_dir, class_name)
        if os.path.exists(class_path):
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

            # Sample random images to avoid processing too many
            if len(image_files) > max_samples:
                image_files = np.random.choice(image_files, max_samples, replace=False)

            for img_file in image_files:
                img_path = os.path.join(class_path, img_file)
                try:
                    # Get image dimensions
                    with Image.open(img_path) as img:
                        width, height = img.size
                        properties['widths'].append(width)
                        properties['heights'].append(height)
                        properties['aspect_ratios'].append(width/height)
                        properties['classes'].append(class_name)

                    # Get file size
                    file_size = os.path.getsize(img_path) / 1024  # KB
                    properties['file_sizes'].append(file_size)

                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    continue

    return properties

def plot_image_properties(properties):
    """Plot various image properties"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    real_mask = np.array(properties['classes']) == 'real'
    fake_mask = np.array(properties['classes']) == 'fake'

    # Width distribution
    axes[0,0].hist([np.array(properties['widths'])[real_mask], 
                   np.array(properties['widths'])[fake_mask]], 
                  bins=30, alpha=0.7, label=['Real', 'Fake'], 
                  color=['#2E8B57', '#CD5C5C'])
    axes[0,0].set_xlabel('Width (pixels)')
    axes[0,0].set_ylabel('Frequency')
    axes[0,0].set_title('Image Width Distribution')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Height distribution
    axes[0,1].hist([np.array(properties['heights'])[real_mask], 
                   np.array(properties['heights'])[fake_mask]], 
                  bins=30, alpha=0.7, label=['Real', 'Fake'], 
                  color=['#2E8B57', '#CD5C5C'])
    axes[0,1].set_xlabel('Height (pixels)')
    axes[0,1].set_ylabel('Frequency')
    axes[0,1].set_title('Image Height Distribution')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    # Aspect ratio distribution
    axes[0,2].hist([np.array(properties['aspect_ratios'])[real_mask], 
                   np.array(properties['aspect_ratios'])[fake_mask]], 
                  bins=30, alpha=0.7, label=['Real', 'Fake'], 
                  color=['#2E8B57', '#CD5C5C'])
    axes[0,2].set_xlabel('Aspect Ratio (W/H)')
    axes[0,2].set_ylabel('Frequency')
    axes[0,2].set_title('Aspect Ratio Distribution')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)

    # File size distribution
    axes[1,0].hist([np.array(properties['file_sizes'])[real_mask], 
                   np.array(properties['file_sizes'])[fake_mask]], 
                  bins=30, alpha=0.7, label=['Real', 'Fake'], 
                  color=['#2E8B57', '#CD5C5C'])
    axes[1,0].set_xlabel('File Size (KB)')
    axes[1,0].set_ylabel('Frequency')
    axes[1,0].set_title('File Size Distribution')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)

    # Box plot for dimensions
    data_for_box = [
        np.array(properties['widths'])[real_mask],
        np.array(properties['widths'])[fake_mask],
        np.array(properties['heights'])[real_mask],
        np.array(properties['heights'])[fake_mask]
    ]

    box_plot = axes[1,1].boxplot(data_for_box, labels=['Real Width', 'Fake Width', 'Real Height', 'Fake Height'])
    axes[1,1].set_ylabel('Pixels')
    axes[1,1].set_title('Dimension Statistics')
    axes[1,1].grid(True, alpha=0.3)

    # Color the boxplots
    colors = ['#2E8B57', '#CD5C5C', '#2E8B57', '#CD5C5C']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Summary statistics
    stats_text = f"""Summary Statistics:

Real Images:
• Avg Width: {np.mean(np.array(properties['widths'])[real_mask]):.0f}px
• Avg Height: {np.mean(np.array(properties['heights'])[real_mask]):.0f}px
• Avg File Size: {np.mean(np.array(properties['file_sizes'])[real_mask]):.1f}KB

Fake Images:
• Avg Width: {np.mean(np.array(properties['widths'])[fake_mask]):.0f}px
• Avg Height: {np.mean(np.array(properties['heights'])[fake_mask]):.0f}px
• Avg File Size: {np.mean(np.array(properties['file_sizes'])[fake_mask]):.1f}KB"""

    axes[1,2].text(0.05, 0.95, stats_text, transform=axes[1,2].transAxes, 
                  fontsize=10, verticalalignment='top', 
                  bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    axes[1,2].set_xlim(0, 1)
    axes[1,2].set_ylim(0, 1)
    axes[1,2].axis('off')
    axes[1,2].set_title('Summary Statistics')

    plt.tight_layout()
    plt.savefig('image_properties.png', dpi=300, bbox_inches='tight')
    plt.show()

def display_sample_images(data_dir, samples_per_class=8):
    """Display sample images from each class"""
    fig, axes = plt.subplots(2, samples_per_class, figsize=(20, 8))

    for class_idx, class_name in enumerate(['real', 'fake']):
        class_path = os.path.join(data_dir, class_name)
        if os.path.exists(class_path):
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

            # Randomly sample images
            sample_files = np.random.choice(image_files, 
                                          min(samples_per_class, len(image_files)), 
                                          replace=False)

            for img_idx, img_file in enumerate(sample_files):
                img_path = os.path.join(class_path, img_file)
                try:
                    img = Image.open(img_path)
                    axes[class_idx, img_idx].imshow(img)
                    axes[class_idx, img_idx].set_title(f'{class_name.title()}', 
                                                     fontsize=12, fontweight='bold')
                    axes[class_idx, img_idx].axis('off')
                except Exception as e:
                    axes[class_idx, img_idx].text(0.5, 0.5, f'Error: {str(e)[:20]}...', 
                                                 ha='center', va='center', 
                                                 transform=axes[class_idx, img_idx].transAxes)
                    axes[class_idx, img_idx].axis('off')

    plt.suptitle('Sample Images from Dataset', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('sample_images.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main EDA function"""
    print("🔍 Starting Exploratory Data Analysis for Deepfake Dataset...")
    print("=" * 60)

    # 1. Count images in all folders
    print("📊 Counting images in dataset...")
    counts = count_images_in_folders(os.getcwd())

    # Print counts
    for split, class_counts in counts.items():
        total = sum(class_counts.values())
        print(f"{split.title()}: Real={class_counts['real']}, Fake={class_counts['fake']}, Total={total}")

    print("\n📈 Creating dataset distribution plots...")
    total_real, total_fake = plot_dataset_distribution(counts)

    # 2. Analyze training set properties
    if os.path.exists(TRAIN_DIR):
        print("\n🔬 Analyzing image properties (sampling from training set)...")
        properties = analyze_image_properties(TRAIN_DIR, max_samples=1000)

        if properties['widths']:  # Check if we have data
            print("\n📊 Creating property analysis plots...")
            plot_image_properties(properties)

            print("\n🖼️  Displaying sample images...")
            display_sample_images(TRAIN_DIR, samples_per_class=6)
        else:
            print("❌ No images found in training directory!")
    else:
        print(f"❌ Training directory not found: {TRAIN_DIR}")

    print("\n✅ EDA Complete! Check the generated PNG files:")
    print("   • dataset_distribution.png")
    print("   • image_properties.png") 
    print("   • sample_images.png")

if __name__ == "__main__":
    main()
