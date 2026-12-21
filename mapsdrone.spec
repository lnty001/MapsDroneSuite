# PyInstaller spec: build a standalone Windows/Linux/macOS app
#   pip install pyinstaller && pyinstaller mapsdrone.spec
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = collect_data_files("pyproj") + collect_data_files("rasterio") + collect_data_files("reportlab")
hidden = collect_submodules("rasterio") + collect_submodules("laspy") + ["lazrs", "contourpy", "ezdxf"]

a = Analysis(["mapsdrone/__main__.py"], pathex=["."], datas=datas, hiddenimports=hidden)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="MapsDroneSuite", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="MapsDroneSuite")
