#!/usr/bin/python3
import glob
import os

struct_bank = glob.glob('../WithoutMP/*.xyz')
struct_MP  = glob.glob('../WithMP/*.xyz')
for id,val in enumerate(struct_bank):
  if id%13 == 0:
    dirname = val.split('/')[-1].split('.')[1]
    os.system(f'mkdir Without_{dirname}')
    os.system(f'cp {val} Indentation.in.lmp SiC.tersoff ./Without_{dirname}')

for id,val in enumerate(struct_MP):
  if id%13 == 0:
    dirname = val.split('/')[-1].split('.')[1]
    os.system(f'mkdir With_{dirname}')
    os.system(f'cp {val} Indentation.in.lmp SiC.tersoff ./With_{dirname}')
