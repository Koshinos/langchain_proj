import os

folder_path = r"C:\Users\tom89\Documents\Coding 2\Langchain proj\data"

print(f"Checking directory: {folder_path}")

if os.path.exists(folder_path):
    files = os.listdir(folder_path)
    if not files:
        print("Directory exists, but it is completely empty.")
    else:
        print(f"Directory exists! Found {len(files)} file(s):")
        for file in files:
            print(f" - {file}")
else:
    print("The 'data' folder DOES NOT exist at this location.")
