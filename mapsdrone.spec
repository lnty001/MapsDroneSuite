# PyInstaller spec: build the standalone app (folder with MapsDroneSuite.exe and MapsDroneCLI.exe)
#   pip install pyinstaller && pyinstaller mapsdrone.spec --noconfirm
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = collect_data_files("pyproj") + collect_data_files("rasterio") + collect_data_files("reportlab")
datas += [("docs/images", "docs/images"), ("mapsdrone/ui/assets", "mapsdrone/ui/assets")]
datas += collect_data_files("pyqtgraph")
hidden = (collect_submodules("mapsdrone") + collect_submodules("rasterio") + collect_submodules("laspy")
          + collect_submodules("pyqtgraph.opengl") + collect_submodules("OpenGL")
          + ["lazrs", "contourpy", "ezdxf", "openpyxl", "scipy.spatial", "scipy.ndimage", "scipy.linalg"])

a = Analysis(["mapsdrone/__main__.py"], pathex=["."], datas=datas, hiddenimports=hidden,
             excludes=["torch", "cupy", "tkinter"])
pyz = PYZ(a.pure)
gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name="MapsDroneSuite", console=False, icon="mapsdrone/ui/assets/eagle.ico")
cli = EXE(pyz, a.scripts, [], exclude_binaries=True, name="MapsDroneCLI", console=True, icon="mapsdrone/ui/assets/eagle.ico")
coll = COLLECT(gui, cli, a.binaries, a.datas, name="MapsDroneSuite")
