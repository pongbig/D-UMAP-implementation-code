from ase.io import read,write
import os,sys
import glob

def convert(file_folder_path:str):
    file_list = glob.glob(file_folder_path+'/*.cif')
    for file in file_list:
        atoms = read(file)
        write(file[:-4]+'.xyz',atoms)
        print(file[:-4]+'.xyz')

def main():
    # file_folder_path = sys.argv[1]
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    convert('./')

if __name__ == '__main__':
  main()