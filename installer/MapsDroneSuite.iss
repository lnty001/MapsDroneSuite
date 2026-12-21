; Inno Setup script: Windows installer for MapsDrone Suite (built by .github/workflows/release.yml)
#ifndef AppVersion
  #define AppVersion "1.2.0"
#endif
[Setup]
AppId={{6E0C2F4B-8B5D-4C1E-9A43-7D2F0B9E5A11}
AppName=MapsDrone Suite
AppVersion={#AppVersion}
AppPublisher=MapsDrone
DefaultDirName={autopf}\MapsDrone Suite
DefaultGroupName=MapsDrone Suite
OutputDir=..\release
OutputBaseFilename=MapsDroneSuite-{#AppVersion}-setup
Compression=lzma2
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
UninstallDisplayIcon={app}\MapsDroneSuite.exe
SetupIconFile=..\mapsdrone\ui\assets\eagle.ico
ChangesAssociations=yes

[Files]
Source: "..\dist\MapsDroneSuite\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\MapsDrone Suite"; Filename: "{app}\MapsDroneSuite.exe"; IconFilename: "{app}\MapsDroneSuite.exe"
Name: "{group}\MapsDrone command prompt"; Filename: "{cmd}"; Parameters: "/k cd /d ""{app}"" && MapsDroneCLI.exe --help"
Name: "{autodesktop}\MapsDrone Suite"; Filename: "{app}\MapsDroneSuite.exe"; IconFilename: "{app}\MapsDroneSuite.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Registry]
Root: HKA; Subkey: "Software\Classes\.mdsproj"; ValueType: string; ValueName: ""; ValueData: "MapsDrone.Project"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\MapsDrone.Project"; ValueType: string; ValueName: ""; ValueData: "MapsDrone Suite project"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\MapsDrone.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\MapsDroneSuite.exe,0"
Root: HKA; Subkey: "Software\Classes\MapsDrone.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\MapsDroneSuite.exe"" ""%1"""

[Run]
Filename: "{app}\MapsDroneSuite.exe"; Description: "Start MapsDrone Suite"; Flags: nowait postinstall skipifsilent
