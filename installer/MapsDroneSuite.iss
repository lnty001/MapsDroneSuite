; Inno Setup script: Windows installer for MapsDrone Suite (built by .github/workflows/release.yml)
#ifndef AppVersion
  #define AppVersion "1.1.1"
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

[Files]
Source: "..\dist\MapsDroneSuite\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\MapsDrone Suite"; Filename: "{app}\MapsDroneSuite.exe"
Name: "{group}\MapsDrone command prompt"; Filename: "{cmd}"; Parameters: "/k cd /d ""{app}"" && MapsDroneCLI.exe --help"
Name: "{autodesktop}\MapsDrone Suite"; Filename: "{app}\MapsDroneSuite.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Run]
Filename: "{app}\MapsDroneSuite.exe"; Description: "Start MapsDrone Suite"; Flags: nowait postinstall skipifsilent
