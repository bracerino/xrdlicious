<div align="center">

![logo](images/logo.png)

</div>

🎥 Overview of the app at **[YouTube](https://youtu.be/jHdaNVB2UWE?si=p4gSo90VTXiJVY7O)**.  

- If you like this application, **please cite 📖**: Lebeda, Miroslav, et al. [XRDlicious: an interactive web-based platform for online calculation of diffraction patterns and radial distribution functions from crystal structures](https://journals.iucr.org/j/issues/2025/05/00/hat5006/index.html). Journal of Applied Crystallography, 2025, 58.5.  
- Optionally, also **please cite 📖**: Lebeda, Miroslav, et al. [Rust-accelerated powder X-ray diffraction simulation for high-throughput and machine-learning-driven materials science](https://journals.iucr.org/j/issues/2026/04/00/hat5023/index.html). Journal of Applied Crystallography, 2026, 59.4.

### Rust viewer and live powder patterns

Run the full app with `python -m streamlit run app.py`, load the SrTiO₃ example and choose **Visualization → Edit atoms**. Drag an atom or edit its species, occupancy or unit cell to compare the original and edited XRD or neutron pattern in real time. Give the result a name and click **Apply edits** to add it to the calculation as a new structure. The live preview uses a single wavelength. The full diffraction controls remain available for detailed calculations.

See the [Rust workspace guide](rust-ui/README.md) for the browser-only version, GitHub Pages deployment, the Windows installer build and verification commands.

### Features
#### Diffraction Calculations
- Compute powder **X-ray (XRD)** and **neutron diffraction (ND)** patterns from crystal structures

#### Radial Distribution Functions
- Generate **partial (PRDF)** and **total (RDF)** radial distribution functions

#### Structure Input Support
- Import structures from:
  - `CIF`
  - `VASP`
  - `LAMMPS (LMP)`
  - `XYZ` (with cell information)

#### Integrated Database Access
- Search and import structures directly from:
  - Materials Project (MP)
  - MC3D
  - Crystallography Open Database (COD)

#### Interactive Structure Editing
- Modify structures directly in the browser:
  - Change elements and occupancies
  - Adjust lattice parameters
  - Convert between **primitive** and **conventional** cells
  - Introduce point defects

#### Format Conversion
- Export structures to:
  - `CIF`, `VASP`, `LMP`, `XYZ`

#### XRD Data Conversion
- Convert between:
  - Different **x-axis representations**
  - File formats: `.ras`, `.xrdml` ↔ `.xy`
Common file formats (.ras, .xrdml ↔ .xy)




# **Use the XRDlicious online**
🔗 Try the application online here: [XRDlicious](https://rdf-xrd-calculator.streamlit.app/)  
🔗 For creation of supercells and point defects, please use the submodule here: [Point defects](https://xrdlicious-point-defects.streamlit.app/)  
🔗 Separated submodule for converting XRD data files between formats (.xrdml, .ras, .raw, .xy) and between different X/Y axis: [Converter](https://xrd-convert.streamlit.app/)  
🔗 For (P)RDF calculations from LAMMPS or XYZ trajectories, please compile separated module locally here: [(P)RDF from LAMMPS/XYZ](https://github.com/bracerino/PRDF-CP2K-LAMMPS)  
🔗 For tutorials how to use the XRDlicious, please visit this site: [implant.fs.cvut.cz/xrdlicious](https://implant.fs.cvut.cz/xrdlicious/)

![XRDlicious web-based application](Illu_images/s1.png)

For more computationally demanding calculations with more extensive data, please compile the code locally on your computer (follow the manual below).
For planned features and modifications in the app, please see the Roadmap on the application website.

# **How to compile and run the XRDlicious locally:** 

### **Prerequisities**: 
- Python 3.x (Tested 3.12)
- Console (For Windows, I recommend to use WSL2 (Windows Subsystem for Linux), or see also below the tutorial for Command Prompt)
- Git (optional for downloading the code)
  


### **Compile the app on Linux/WSL**  
Open your terminal console and write the following commands (the bold text):  
(Optional) Install Git:  
      **sudo apt update**  
      **sudo apt install git**    
      
1) Download the XRDlicious code from GitHub (or download it manually without Git on the following link by clicking on 'Code' and 'Download ZIP', then extract the ZIP. With Git, it is automatically extracted):  
      **git clone https://github.com/bracerino/xrdlicious.git**

2) Navigate to the downloaded project folder:  
      **cd xrdlicious/**

3) Create a Python virtual environment to prevent possible conflicts between packages:  
      **python3 -m venv xrdlicious_env**

4) Activate the Python virtual environment (before activating, make sure you are inside the xrdlicious folder):  
      **source xrdlicious_env/bin/activate**
   
5) Install all the necessary Python packages:  
      **pip install -r requirements.txt**

6) Run the XRDlicious app (always before running it, make sure to activate its Python virtual environment (Step 4):  
     **streamlit run app.py**  (or 'streamlit run prdf_app.py' for (P)RDF separated module)
7) Open the localhost link (localhost:8501) in a browser, enjoy using the app :)
8) To update the application, write in the main folder:
     **git pull**  

---

### **Compile the app on Windows (Command Prompt)**  
Open your terminal console and write the following commands (the bold text):  
(Optional) Install Git:  
      **winget install --id Git.Git -e --source winget**   
      **Restart console**  
      
1) Download the XRDlicious code from GitHub (or download it manually without Git on the following link by clicking on 'Code' and 'Download ZIP', then extract the ZIP. With Git, it is automatically extracted):  
      **git clone https://github.com/bracerino/xrdlicious.git**

2) Navigate to the downloaded project folder:  
      **cd xrdlicious/**

3) Create a Python virtual environment to prevent possible conflicts between packages:  
      **python3 -m venv xrdlicious_env**

4) Activate the Python virtual environment (before activating, make sure you are inside the xrdlicious folder):  
      **xrdlicious_env\Scripts\activate.bat**
   
5) Install all the necessary Python packages:  
      **pip install -r requirements.txt**

6) Run the XRDlicious app (always before running it, make sure to activate its Python virtual environment (Step 4):  
     **streamlit run app.py**  (or 'streamlit run prdf_app.py' for (P)RDF separated module)
7) Open the localhost link (localhost:8501) in a browser, enjoy using the app :)   
8) To update the application, write in the main folder:
     **git pull**
---
   
### **Tested versions of Python packages**
Python 3.12.3, 3.13.2  
- streamlit==1.45.1  
- numpy==1.26.4  
- matplotlib==3.10.3  
- ase==3.25.0  
- matminer==0.9.3  
- pymatgen==2025.5.28  
- py3Dmol==2.4.2  
- plotly==6.1.2  
- streamlit-plotly-events  
- setuptools  
- mp-api==0.45.3  
- pillow==11.2.1  
- psutil==7.0.0  

## Current functions:
### Structure retrieval from databases
- Search interface for MP, AFLOW, and COD databases. Structures can be directly added to the application, or their CIF can be downloaded and they can be accessed on the original link.
![Search in MP, AFLOw, COD databases.](Illu_images/search_database.png)

### Structure visualization and modification 
- Visualize data, modify atomic elements, occupancies, and lattice parameters, download structures in CIF, VASP, LMP, XYZ (with lattice) formats
![Structure visualization and modification](Illu_images/str_visu.png)

### Powder XRD and ND patterns
- Calculate theoretical powder XRD, ND patterns from uploaded structures or structures retrieved from MP, AFLOW, and COD databases. Upload experimental diffraction data (.xy format) and subtract their backgroud for comparison with theoretical patterns.
![Calculated XRD diffraction patterns for multiple files compared with experimental measurement.](Illu_images/xrd_nd.png)

### Partial (PRDF) and total (RDF) radial distribution functions
- Calculate (P)RDF from the uploaded structures
![(P)RDF calculation.](Illu_images/prdf.png)

### (P)RDF from LAMMPS or XYZ trajectories
- Calculate (P)RDF from the trajectory file (.lammps or .xyz) at given frame sampling. Allows to plot average (P)RDF across the selected frames, or (P)RDF at individual frames with the animation showing its (P)RDF evolution over time. Requires [separated local compilation](https://github.com/bracerino/PRDF-CP2K-LAMMPS) due to the high computational demand.  
![(P)RDF for trajectories.](Illu_images/prdf_trajectory.png)

### Interactive data visualization and XRD data conversion
- Upload multiple two column data files and perform operations, such as automatic vertical stacking, or convert XRD data between different wavelengths or q-space and d-space representations.
![Interactive data plot.](Illu_images/int_plot.png)

### Powder diffraction file formats conversion
- Convert from .xrdml (PANalytical), .ras (Rigaku), .raw (Bruker) data formats into .xy format and vice versa. It is possible to upload multiple files and perform batch conversion.
![Covert file formats](Illu_images/data_file_convert.png)
