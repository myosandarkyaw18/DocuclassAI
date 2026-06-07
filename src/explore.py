
"""
Step 1 of the DocuClassAI pipeline.
 
Walks through the dataset folder, lists every document-type subfolder,
counts how many PDF/DOCX/DOC/TXT files each one contains, and saves a
summary CSV ('folder_summary.csv') """
import os 
from pathlib import Path 
import pandas as pd


BASE = Path(__file__).resolve().parent.parent

def explore_folders(base_dir):
    " look for what folders and files I have"
    
    base_path = Path(base_dir)
    
    if not base_path.exists():
        print(f" ERROR: Path does not exist: {base_dir}")
        print("\n To find your path:")
        print("   1. Open Finder")
        print("   2. Navigate to your folder")
        print("   3. Right-click the folder → 'Get Info'")
        print("   4. Copy the path shown under 'Where:'")
        return None
    
    # Print a header so the console output is easy to scan
    print("="*70)
    print(" EXPLORING YOUR FOLDERS")
    print("="*70)
    print(f"\nBase directory: {base_dir}\n")
    
    
    # Find all folders (each = document type)
    folders = [f for f in base_path.iterdir() if f.is_dir() and not f.name.startswith('.')]
    
    if len(folders) == 0:
        print(" No folders found!")
        print("Make sure you're pointing to the parent folder containing all document type folders")
        return None
    
    print(f"Found {len(folders)} document type folders:\n")
    
    # Count files in each folder
    folder_data = []
    total_files = 0
    
    # iterating the folders alphbatically so the output is stable between them
    for folder in sorted(folders):
        # Get all files (not hidden)
        files = [f for f in folder.iterdir() 
                if f.is_file() 
                and not f.name.startswith('.')
                and f.suffix.lower() in ['.pdf', '.docx', '.doc', '.txt']]
        
        # Record the count for this category and add to the running total
        num_files = len(files)
        total_files += num_files
        
        
        print(f"   {folder.name}")
        print(f"     └─ {num_files} documents")
        
        # saving one role per catrgory 
        folder_data.append({
            'Document_Type': folder.name,
            'Number_of_Files': num_files,
            'Folder_Path': str(folder)
        })
    # Final totals
    print(f"\n{'='*70}")
    print(f"TOTAL: {total_files} documents across {len(folders)} categories")
    print(f"{'='*70}\n")
    
    # Save to CSV
    df = pd.DataFrame(folder_data)
    df.to_csv('folder_summary.csv', index=False)
    print("Saved summary to: folder_summary.csv")
    
    return df

# Run it
if __name__ == "__main__":
    print("\nStep 1: Exploring Your Document Folders\n")
    df = explore_folders(BASE)
    
    if df is not None:
        print("\nSUCCESS! Your folders are ready to analyze.")
        print("\n Next step: Run 'python step2_count_files.py'")
    else:
        print("\n Please fix the path and try again")

