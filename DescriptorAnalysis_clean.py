# %%
# env:wsl/ai4materials
from ase.io import read
from ase.atoms import Atoms
import dscribe.descriptors as desc
from cmcrameri import cm as cmc
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
from cycler import cycler
import os,sys,glob
os.chdir(os.path.dirname(sys.argv[0]))
import pandas as pd
import seaborn as sns

from pymatgen.ext.matproj import MPRester
from pymatgen.io.ase import AseAtomsAdaptor
from ase.io import write
my_api_key = os.environ.get("MP_API_KEY", "")  # Set MP_API_KEY to enable Materials Project download cells




protodir = './prototype'
Pattern = "*"
proto = glob.glob(os.path.join(protodir,Pattern))
ColorCycle = mpl.cycler(color=np.delete(cmc.batlowS.colors,1,axis = 0))
MarkerCycle = mpl.cycler(marker=[".","v","1","8","P","*","x"])
config = {
  "font.family": 'serif', # 衬线字体
  "font.size": 10, # 相当于小四大小
  "font.serif": ['SimSun'], # 宋体
  "mathtext.fontset": 'stix', # matplotlib渲染数学字体时使用的字体，和Times New Roman差别不大
  'axes.unicode_minus': False, # 处理负号，即-号
  "figure.constrained_layout.use":True, # 保持子图的长宽比
  'figure.dpi':200, # 显示图片的dpi
  'axes.prop_cycle': ColorCycle[0:7]+MarkerCycle,#line and markerstyle
}
mpl.rcParams.update(config)

motherdir = os.getcwd()
def dataload(prototypes_folder_path=os.path.join(motherdir,'prototype'),supercell_enable=False,miniatoms=None,scale_enable=False,scale=None):
  '''
  prototypes_folder_path: 
    dir path containing ase readable prototype file
  Super_cell_enable:
    True: 
      return supercell of prototype
    False:
      turn off supercell operation
  minatoms:
    the number of atoms in the prototype after supercell operation
  scale_enable:
    True:
      scale the prototype to the same size
    False:
      turn off scaling
  scale:
    the size of the prototype
  '''
  Pattern = "*"
  proto = glob.glob(os.path.join(prototypes_folder_path,Pattern))

  SiC = {}
  # prinstine
  for path in proto:
    SiC[os.path.basename(path).strip(".cif")] = read(path)

  if supercell_enable:
    if miniatoms is None:
      raise ValueError('miniatoms must be specified when supercell_enable is True')
    
    else:
      for key,prototype in SiC.items():
        prototype.set_pbc(True)
        replica = 0
        while (prototype*(replica,replica,replica)).get_number_of_atoms() < miniatoms:
            replica += 1
        prototype *= (replica,replica,replica)

    if scale_enable:
      if scale is None:
        raise ValueError('scale must be specified when scale_enable is True')

      else:
        for key,prototype in SiC.items():
          prototype.set_pbc(True)
          prototype.set_cell(prototype.get_cell()*scale)

  for key,pro in SiC.items():
    print("{key}:{nums}".format(key=key,nums=pro.get_global_number_of_atoms()))

  return SiC


# %%
# SiC = dataload(supercell_enable=True,miniatoms=100)
SiC = dataload()

# %%
atoms_max_num = 8
cm = desc.CoulombMatrix(
  n_atoms_max=atoms_max_num,
  flatten = False
)

# Sine Matrix desciptor API:dscribe.descriptors.SineMatrix
sm = desc.SineMatrix(
  n_atoms_max=atoms_max_num,
  flatten = False
)

# Ewald Matrix desciptor API:dscribe.descriptors.EwaldMatrix

esm = desc.EwaldSumMatrix(
  n_atoms_max=atoms_max_num,
  permutation="none",
  flatten = False
)

mbtr = desc.MBTR(
      species=["Si", "C"],
      k1={
          "geometry": {"function": "atomic_number"},
          "grid": {"min": 0, "max": 14, "n": 100, "sigma": 0.1},
      },
      k2={
          "geometry": {"function": "inverse_distance"},
          "grid": {"min": 0, "max": 1, "n": 100, "sigma": 0.1},
          "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
      },
      k3={
          "geometry": {"function": "cosine"},
          "grid": {"min": -1, "max": 1, "n": 100, "sigma": 0.1},
          "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
      },
      periodic=True,
)

mbtr1 = desc.MBTR(
      species=["Si", "C"],
      k1={
          "geometry": {"function": "atomic_number"},
          "grid": {"min": 0, "max": 14, "n": 100, "sigma": 0.1},
      },
      periodic=True
)

mbtr2 = desc.MBTR(
      species=["Si", "C"],
      k2={
          "geometry": {"function": "inverse_distance"},
          "grid": {"min": 0, "max": 1, "n": 100, "sigma": 0.1},
          "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
      },
      periodic=True
)

mbtr3 = desc.MBTR(
      species=["Si", "C"],
      k3={
          "geometry": {"function": "cosine"},
          "grid": {"min": -1, "max": 1, "n": 100, "sigma": 0.1},
          "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
      },
      periodic=True
)

# %%
Coul = cm.create(SiC['SiC_4H'])
sine = sm.create(SiC['SiC_4H'])
elwad =esm.create(SiC['SiC_4H'])
MBTR = mbtr.create(SiC['SiC_4H'])
MBTR1 = mbtr1.create(SiC['SiC_4H'])
MBTR2 = mbtr2.create(SiC['SiC_4H'])
MBTR3 = mbtr3.create(SiC['SiC_4H'])

# %%
ax = sns.heatmap(Coul,annot=True,cmap=cmc.vik,fmt='.1f',cbar=False,square=True,annot_kws={'size':8})
ax.set_xticks([])
ax.set_yticks([])
plt.savefig(os.path.join(motherdir,'Coulomb_4H.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'Coulomb_4H.pdf'),dpi=300)

# %%
ax = sns.heatmap(sine,annot=True,cmap=cmc.vik,fmt='.1f',cbar=False,square=True,annot_kws={'size':8})
ax.set_xticks([])
ax.set_yticks([])
plt.savefig(os.path.join(motherdir,'sine_4H.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'sine_4H.pdf'),dpi=300)

# %%
ax = sns.heatmap(elwad,annot=True,cmap=cmc.vik,fmt='.1f',cbar=False,square=True,annot_kws={'size':8})
ax.set_xticks([])
ax.set_yticks([])
plt.savefig(os.path.join(motherdir,'elwad_4H.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'elwad_4H.pdf'),dpi=300)

# %%
fig,axe = plt.subplots(2,2,figsize=(8,8))
axe[0,0].plot(MBTR1,ms=0,lw=2)
axe[0,0].set_xlabel("x")
axe[0,0].set_xlim(0,MBTR1.shape[0])

axe[0,1].plot(MBTR2,ms=0,lw=2)
axe[0,1].set_xlabel("x")
axe[0,1].set_xlim(0,MBTR2.shape[0])

axe[1,0].plot(MBTR3,ms=0,lw=2)
axe[1,0].set_xlabel("x")
axe[1,0].set_xlim(0,MBTR3.shape[0])

axe[1,1].plot(MBTR,ms=0,lw=2)
axe[1,1].axvspan(0,MBTR1.shape[0],alpha=0.5,color="blue",linestyle='--')
axe[1,1].axvspan(MBTR1.shape[0],MBTR1.shape[0]+MBTR2.shape[0],alpha=0.5,color="red",linestyle='--')
axe[1,1].axvspan(MBTR1.shape[0]+MBTR2.shape[0],MBTR.shape[0],alpha=0.5,color="gray",linestyle='--')
axe[1,1].set_xlim(0,MBTR.shape[0])
axe[1,1].set_xlabel("x")

plt.savefig(os.path.join(motherdir,"MBTR.png"),dpi=300)
plt.savefig(os.path.join(motherdir,"MBTR.pdf"),dpi=300)

# %%
lmbtr = desc.LMBTR(
      species=["Si", "C"],
      k2={
      "geometry": {"function": "inverse_distance"},
      "grid": {"min": 0, "max": 1, "n": 100, "sigma": 0.1},
      "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
      },
      k3={
          "geometry": {"function": "cosine"},
          "grid": {"min": -1, "max": 1, "n": 100, "sigma": 0.1},
          "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
      },
      periodic=False,
      normalization="l2_each"
)

LMBTR = lmbtr.create(SiC['SiC_4H'])

# %%
ax = sns.heatmap(LMBTR,cmap=cmc.vik,cbar=True,robust = True)
ax.set_xticks([])
ax.set_yticks(np.arange(len(SiC['SiC_4H']))+0.5,SiC['SiC_4H'].get_chemical_symbols())
plt.savefig(os.path.join(motherdir,'LMBTR.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'LMBTR.pdf'),dpi=300)

# %%
acsf = desc.ACSF(
  species=['Si','C'],
  rcut = 6.0,
  g2_params=np.ones((8,2)),
  g3_params=np.ones((8)),
  g4_params=np.ones((8,3)),
  g5_params=np.ones((8,3)),  
)
ACSF = acsf.create(SiC['SiC_4H'])
ax = sns.heatmap(ACSF,cmap=cmc.vik,cbar=True,robust = True)
ax.set_xticks([])
ax.set_yticks(np.arange(len(SiC['SiC_4H']))+0.5,SiC['SiC_4H'].get_chemical_symbols())
plt.savefig(os.path.join(motherdir,'ACSF.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'ACSF.pdf'),dpi=300)

# %%
soap = desc.SOAP(
  species=['Si','C'],
  rcut = 6.0,
  nmax = 9,
  lmax = 6,
  rbf = "polynomial",
  # average = "outer"
)
SOAP = soap.create(SiC['SiC_4H'])
ax = sns.heatmap(SOAP,cmap=cmc.vik,cbar=True,robust = True)
ax.set_xticks([])
ax.set_yticks(np.arange(len(SiC['SiC_4H']))+0.5,SiC['SiC_4H'].get_chemical_symbols())
plt.savefig(os.path.join(motherdir,'SOAP.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'SOAP.pdf'),dpi=300)

# %%
with MPRester(api_key=my_api_key) as mpr:
    ls_mat_ids = mpr.get_materials_ids(chemsys_formula="SiC")
    for mat_id in ls_mat_ids:
        mat_info = []
        mat_spacegroup = mpr.get_data(chemsys_formula_id=mat_id, prop="spacegroup")
        mat_structure = mpr.get_structure_by_material_id(mat_id, final=True, conventional_unit_cell=False)
        ase_structure = AseAtomsAdaptor.get_atoms(mat_structure)
        ase_structure.info = mat_spacegroup
        write(os.path.join(motherdir,str(mat_spacegroup[0]['spacegroup']['number'])+mat_id+".json"),ase_structure)
        del ase_structure
        print(mat_id)

# %%
with MPRester(api_key=my_api_key) as mpr:
    ls_mat_ids = mpr.get_materials_ids(chemsys_formula="SiC")
    for mat_id in ls_mat_ids:
      mat_data = mpr.get_data(chemsys_formula_id=mat_id)
      try:
        bulk_modulus=mat_data[0]["elasticity"]['G_Voigt']
        shear_modulus = mat_data[0]["elasticity"]['K_Voigt']
        print(mat_id,'\t',bulk_modulus,'\t',shear_modulus,'\n')
      except:
        print(mat_id,'\t',"none",'\t',"none",'\n')


# %%
def dataload_json(prototypes_folder_path=os.path.join(motherdir,'prototype'),supercell_enable=False,miniatoms=None,scale_enable=False,scale=None):
  '''
  prototypes_folder_path: 
    dir path containing ase readable prototype file
  Super_cell_enable:
    True: 
      return supercell of prototype
    False:
      turn off supercell operation
  minatoms:
    the number of atoms in the prototype after supercell operation
  scale_enable:
    True:
      scale the prototype to the same size
    False:
      turn off scaling
  scale:
    the size of the prototype
  '''
  Pattern = "*.json"
  proto = glob.glob(os.path.join(prototypes_folder_path,Pattern))

  SiC = {}
  # prinstine
  for path in proto:
    SiC[os.path.basename(path).strip(".json")] = read(path)

  if supercell_enable:
    if miniatoms is None:
      raise ValueError('miniatoms must be specified when supercell_enable is True')
    
    else:
      for key,prototype in SiC.items():
        prototype.set_pbc(True)
        replica = 0
        while (prototype*(replica,replica,replica)).get_number_of_atoms() < miniatoms:
            replica += 1
        prototype *= (replica,replica,replica)

    if scale_enable:
      if scale is None:
        raise ValueError('scale must be specified when scale_enable is True')

      else:
        for key,prototype in SiC.items():
          prototype.set_pbc(True)
          prototype.set_cell(prototype.get_cell()*scale)

  for key,pro in SiC.items():
    print("{key}:{nums}".format(key=key,nums=pro.get_global_number_of_atoms()))

  return SiC

# %%
SiC_json=dataload_json()

# %%
# definition descriptor
atoms_max_num = 120
cm = desc.CoulombMatrix(
  n_atoms_max=atoms_max_num,
  permutation="eigenspectrum",
  flatten = True
)

# Sine Matrix desciptor API:dscribe.descriptors.SineMatrix
sm = desc.SineMatrix(
  n_atoms_max=atoms_max_num,
  permutation="eigenspectrum",
  flatten = True
)

# Ewald Matrix desciptor API:dscribe.descriptors.EwaldMatrix

esm = desc.EwaldSumMatrix(
  n_atoms_max=atoms_max_num,
  permutation="eigenspectrum",
  flatten = True,
)

mbtr = desc.MBTR(
      species=["Si", "C"],
      k1={
          "geometry": {"function": "atomic_number"},
          "grid": {"min": 0, "max": 14, "n": 100, "sigma": 0.1},
      },
      k2={
          "geometry": {"function": "inverse_distance"},
          "grid": {"min": 0, "max": 1, "n": 100, "sigma": 0.1},
          "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
      },
      k3={
          "geometry": {"function": "cosine"},
          "grid": {"min": -1, "max": 1, "n": 100, "sigma": 0.1},
          "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
      },
      periodic=True,
)

soap = desc.SOAP(
  species=['Si','C'],
  rcut = 6.0,
  nmax = 9,
  lmax = 6,
  rbf = "polynomial",
  # average = "outer"
)

def acsf_gen(struct:Atoms):
  n = len(struct)
  acsf = desc.ACSF(
  species=['Si','C'],
  rcut = 6.0,
  g2_params=np.ones((n,2)),
  g3_params=np.ones((n)),
  g4_params=np.ones((n,3)),
  g5_params=np.ones((n,3)),  
  )
  descriptor = acsf.create(struct)
  return np.nan_to_num(descriptor,nan=0.0,posinf=1e5,neginf=-1e5)

lmbtr = desc.LMBTR(
      species=["Si", "C"],
      k2={
      "geometry": {"function": "inverse_distance"},
      "grid": {"min": 0, "max": 1, "n": 100, "sigma": 0.1},
      "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
      },
      k3={
          "geometry": {"function": "cosine"},
          "grid": {"min": -1, "max": 1, "n": 100, "sigma": 0.1},
          "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
      },
      periodic=True
)

# %%
SiC_cm = {key:cm.create(prototype) for key,prototype in SiC_json.items()}
SiC_sm = {key:sm.create(prototype) for key,prototype in SiC_json.items()}
SiC_esm = {key:sm.create(prototype) for key,prototype in SiC_json.items()}
SiC_acsf = {key:acsf_gen(prototype) for key,prototype in SiC_json.items()}
SiC_soap = {key:soap.create(prototype) for key,prototype in SiC_json.items()}
SiC_lmbtr = {key:lmbtr.create(prototype) for key,prototype in SiC_json.items()}
SiC_mbtr = {key:mbtr.create(prototype) for key,prototype in SiC_json.items()}

# %%
def align_shape(NarryList:list):
  Axis_0 = [_.shape[0] for _ in NarryList]
  Axis_1 = [_.shape[1] for _ in NarryList]
  max_0 = np.max(Axis_0)
  max_1 = np.max(Axis_1)
  aligned_NarryList = []
  for i in NarryList:
    pad_num = (max_0 - i.shape[0],max_1 - i.shape[1])
    aligned_NarryList.append(np.pad(i,((0,pad_num[0]),(0,pad_num[1])),mode="constant",constant_values=0))
  return aligned_NarryList

# %%
from dscribe.kernels import AverageKernel,REMatchKernel
from sklearn.preprocessing import normalize

# %%
aver = AverageKernel(metric="cosine")
features_cm = [proto.reshape(1, -1) for proto in SiC_cm.values()]
similarity_cm = aver.create(features_cm)
features_sm = [proto.reshape(1, -1) for proto in SiC_sm.values()]
similarity_sm = aver.create(features_sm)
features_esm = [proto.reshape(1, -1) for proto in SiC_esm.values()]
similarity_esm = aver.create(features_esm)
features_mbtr = [proto.reshape(1, -1) for proto in SiC_mbtr.values()]
similarity_mbtr = aver.create(features_mbtr)
similarity = {
  "Coulomb matrix":similarity_cm,
  "Sine matrix":similarity_sm,
  "Ewald sum matrix":similarity_esm,
  "Many-body Tensor Representation (MBTR)":similarity_mbtr,
}
# for i,(key,sim) in enumerate(similarity.items()):
#   axe[i//2,i%2].imshow(sim,cmap=cmc.vik) 
#   axe[i//2,i%2].set_title(key)

# %%
ax = sns.heatmap(similarity["Coulomb matrix"],cmap=cmc.vik,cbar=True,robust = True,square=True)
ax.tick_params(axis='both',labelsize=8)
ax.set_title("(a) Coulomb matrix")
plt.savefig(os.path.join(motherdir,'Coulomb matrix similarity_cosine.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'Coulomb matrix similarity_cosine.pdf'),dpi=300)

# %%
ax = sns.heatmap(similarity["Ewald sum matrix"],cmap=cmc.vik,cbar=True,robust = True,square=True)
ax.tick_params(axis='both',labelsize=8)
ax.set_title("(b) Ewald sum matrix")
plt.savefig(os.path.join(motherdir,'Ewald sum matrix similarity_cosine.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'Ewald sum matrix similarity_cosine.pdf'),dpi=300)

# %%
ax = sns.heatmap(similarity["Sine matrix"],cmap=cmc.vik,cbar=True,robust = True,square=True)
ax.tick_params(axis='both',labelsize=8)
ax.set_title("(c) Sine matrix")
plt.savefig(os.path.join(motherdir,'Sine matrix similarity_cosine.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'Sine matrix similarity_cosine.pdf'),dpi=300)

# %%
ax = sns.heatmap(similarity["Many-body Tensor Representation (MBTR)"],cmap=cmc.vik,cbar=True,robust=True,square=True)
ax.tick_params(axis='both',labelsize=8)
ax.set_title("(d) MBTR")
plt.savefig(os.path.join(motherdir,'Many-body Tensor Representation (MBTR) similarity_cosine.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'Many-body Tensor Representation (MBTR) similarity_cosine.pdf'),dpi=300)

# %%
re = REMatchKernel(metric="cosine")
features_acsf = [normalize(proto) for proto in SiC_acsf.values()]
similarity_acsf = re.create(align_shape(features_acsf))
features_lmbtr = [normalize(proto) for proto in SiC_lmbtr.values()]
similarity_lmbtr = re.create(features_lmbtr)
features_soap = [normalize(proto) for proto in SiC_soap.values()]
similarity_soap = re.create(features_soap)
similarity = {
  "Local many-body tensor representation (LMBTR)":similarity_lmbtr,
  "Atom-centered symmetry functions (ACSF)":similarity_acsf,
  "Smooth overlap of atomic positions (SOAP)":similarity_soap,
}

# fig,axe = plt.subplots(2,2,figsize=(10,10))

# axe[0,0].matshow(similarity["Local many-body tensor representation (LMBTR)"],cmap=cmc.vik)
# axe[0,0].set_title("Local many-body tensor representation (LMBTR)")

# axe[0,1].matshow(similarity["Atom-centered symmetry functions (ACSF)"],cmap=cmc.vik)
# axe[0,1].set_title("Atom-centered symmetry functions (ACSF)")

# axe[1,0].matshow(similarity["Smooth overlap of atomic positions (SOAP)"],cmap=cmc.vik)
# axe[1,0].set_title("Smooth overlap of atomic positions (SOAP)")

# plt.savefig(os.path.join(motherdir,'similarity_locol_cosine.png'),dpi=300)
# plt.savefig(os.path.join(motherdir,'similarity_locol_cosine.pdf'),dpi=300)

# %%
ax = sns.heatmap(similarity["Local many-body tensor representation (LMBTR)"],cmap=cmc.vik,robust=True,cbar=True,square=True,cbar_kws={"format":"%1.3f"})
ax.tick_params(axis='both',labelsize=8)
ax.set_title("(a) LMBTR")
plt.savefig(os.path.join(motherdir,'Local many-body tensor representation (LMBTR) similarity_cosine.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'Local many-body tensor representation (LMBTR) similarity_cosine.pdf'),dpi=300)

# %%
ax = sns.heatmap(similarity["Atom-centered symmetry functions (ACSF)"],cmap=cmc.vik,robust=True,cbar=True,square=True,cbar_kws={"format":"%1.3f"})
ax.tick_params(axis='both',labelsize=8)
ax.set_title("(b) ACSF")
plt.savefig(os.path.join(motherdir,'Atom-centered symmetry functions (ACSF) similarity_cosine.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'Atom-centered symmetry functions (ACSF) similarity_cosine.pdf'),dpi=300)

# %%
ax = sns.heatmap(similarity["Smooth overlap of atomic positions (SOAP)"],cmap=cmc.vik,robust=True,cbar=True,square=True,cbar_kws={"format":"%1.3f"})
ax.tick_params(axis='both',labelsize=8)
ax.set_title("(c) SOAP")
plt.savefig(os.path.join(motherdir,'Smooth overlap of atomic positions (SOAP) similarity_cosine.png'),dpi=300)
plt.savefig(os.path.join(motherdir,'Smooth overlap of atomic positions (SOAP) similarity_cosine.pdf'),dpi=300)

# %%
id_list=[ky[3:] for ky in SiC_json.keys()]
with MPRester(api_key=my_api_key) as mpr:
  for mat_id in id_list:
      # mat_spacegroup = mpr.get_data(chemsys_formula_id=mat_id, prop="spacegroup")
      # print(mat_spacegroup[0]['material_id'],
      #       mat_spacegroup[0]['spacegroup']['symbol'],
      #       mat_spacegroup[0]['spacegroup']['crystal_system'],
      #       sep='\t')
      mat_data = mpr.get_data(chemsys_formula_id=mat_id)
      # print(round(mat_data[0]['band_gap'],3),round(mat_data[0]['density'],3),sep='\t')

# %%


