import os

def clean_filenames(root_folder):
    print("Cleaning file and folder names...")
    for root, dirs, files in os.walk(root_folder, topdown=False):  # bottom-up to safely rename folders
        # Rename files
        for name in files:
            old_path = os.path.join(root, name)
            new_name = name.strip()
            new_path = os.path.join(root, new_name)
            if old_path != new_path:
                print(f"Renaming file: {old_path} → {new_path}")
                os.rename(old_path, new_path)

        # Rename directories
        for dir_name in dirs:
            old_dir = os.path.join(root, dir_name)
            new_dir_name = dir_name.strip()
            new_dir = os.path.join(root, new_dir_name)
            if old_dir != new_dir:
                print(f"Renaming folder: {old_dir} → {new_dir}")
                os.rename(old_dir, new_dir)

def check_remaining_whitespace(root_folder):
    print("\nChecking for remaining trailing spaces...")
    found = False
    for root, _, files in os.walk(root_folder):
        for f in files:
            if f != f.strip():
                print(f"Still has trailing space: {os.path.join(root, f)}")
                found = True
    if not found:
        print("All filenames are clean.")

if __name__ == "__main__":
    DATASET_ROOT = "dataset"  
    clean_filenames(DATASET_ROOT)
    check_remaining_whitespace(DATASET_ROOT)
