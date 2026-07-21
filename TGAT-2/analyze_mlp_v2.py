import torch
import torch.nn as nn
import numpy as np
from Fraud_mlp_v2 import FraudMLP_3

def analyze_model_weights_3(pth_file="fraud_mlp_3_inputs.pth"):
    checkpoint = torch.load(pth_file, map_location="cpu", weights_only=True)
    dim_base = checkpoint["dim_base"]
    dim_tgat = checkpoint["dim_tgat"]
    dim_gae = checkpoint["dim_gae"]
    
    model = FraudMLP_3(dim_base, dim_tgat, dim_gae)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # Веса первого слоя
    first_layer_weights = model.net[0].weight.data.numpy()
    
    # L1 норма
    feature_importance = np.sum(np.abs(first_layer_weights), axis=0)
    
    # Разбиваем на 3 части: Base, TGAT, GAE
    base_importance = feature_importance[:dim_base]
    tgat_importance = feature_importance[dim_base : dim_base+dim_tgat]
    gae_importance = feature_importance[dim_base+dim_tgat : ]
    
    total_importance = np.sum(feature_importance)
    base_percent = (np.sum(base_importance) / total_importance) * 100
    tgat_percent = (np.sum(tgat_importance) / total_importance) * 100
    gae_percent = (np.sum(gae_importance) / total_importance) * 100
    
    print("=== Анализ влияния признаков (Feature Importance) ===")
    print(f"Влияние Base (Матрица X): {base_percent:.2f}%")
    print(f"Влияние TGAT:             {tgat_percent:.2f}%")
    print(f"Влияние GAE:              {gae_percent:.2f}%")

if __name__ == "__main__":
    analyze_model_weights_3()
