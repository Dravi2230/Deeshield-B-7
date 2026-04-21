import os
import subprocess

def setup_dataset_and_train():
    dataset_dir = "dataset"
    print("Preparing to run the training pipeline with local data...")
    
    # Create folder structure in case they don't exist
    for split in ['train', 'val']:
        for cls in ['REAL', 'FAKE']:
            os.makedirs(os.path.join(dataset_dir, split, cls), exist_ok=True)
            
    print("\n==================================")
    print("LAUNCHING TRAINING PIPELINE")
    print("==================================\n")
    
    # Run train.py using the existing dataset or dummy fallback 
    try:
        subprocess.run([
            ".venv/Scripts/python.exe", 
            "model/train.py", 
            "--epochs", "20", 
            "--data_dir", dataset_dir
        ])
    except Exception as e:
        print(f"Error launching training: {e}")

if __name__ == '__main__':
    setup_dataset_and_train()
