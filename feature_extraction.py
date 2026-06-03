import cv2
import numpy as np
import pandas as pd
import os
from skimage.feature import graycomatrix, graycoprops

def extract_features(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    img = cv2.resize(img, (128, 128))
    
    # Spatial Analysis (Sobel) 
    # Gx ve Gy Gradient Magnitude Map 
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(np.square(sobelx) + np.square(sobely))
    
    #  Global Edge Density 
    global_edge_density = np.mean(magnitude)
    #  Local Variation 
    edge_std = np.std(magnitude)
    
    # Texture Analysis (GLCM) 
    img_rescaled = (img // 8).astype(np.uint8)
    
    # Four different angles for rotational invariance (0, 45, 90, 135 degrees)
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(img_rescaled, distances=[5], angles=angles, levels=32, symmetric=True, normed=True)
    
    # The average of the 4 basic descriptors based on angles.
    contrast = np.mean(graycoprops(glcm, 'contrast'))
    homogeneity = np.mean(graycoprops(glcm, 'homogeneity'))
    energy = np.mean(graycoprops(glcm, 'energy'))
    correlation = np.mean(graycoprops(glcm, 'correlation'))
    
    # A total of 6-dimensional feature vectors (V = [d1, d2, d3, d4, d5, d6])
    return [
        global_edge_density, 
        edge_std,
        contrast,
        homogeneity,
        energy,
        correlation
    ]


base_path = r"C:\Users\HP\OneDrive\Desktop\FOREST_DATASET\Proje_Dataset"
categories = {'class_0_positive': 0, 'class_1_background': 1, 'class_2_confuser': 2}
all_data = []

print(" Feature extraction was initiated using academic parameters....")

for set_type in ['train', 'test', 'valid']:
    for folder_name, label in categories.items():
        current_path = os.path.join(base_path, set_type, folder_name, 'images')
        if not os.path.exists(current_path):
            current_path = os.path.join(base_path, set_type, folder_name)
            if not os.path.exists(current_path): continue
            
        for file in os.listdir(current_path):
            if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                full_path = os.path.join(current_path, file)
                features = extract_features(full_path)
                if features:
                    all_data.append(features + [label, set_type])


columns = ['edge_density', 'edge_std', 'contrast', 'homogeneity', 'energy', 'correlation', 'label', 'set_type']
df = pd.DataFrame(all_data, columns=columns)
df.to_csv('uav_smoke_features_FINAL.csv', index=False)

print(f"\n Process Complete! Image {len(df)} has been processed as a 6-dimensional vector..")

