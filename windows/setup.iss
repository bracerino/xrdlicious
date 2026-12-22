[Setup]
AppId=XRDlicious
AppName=XRDlicious
AppVersion={#BuildVersion}
DefaultDirName={localappdata}\Programs\XRDlicious
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=output
OutputBaseFilename=XRDlicious-Setup-x64
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\XRDlicious.exe

[Files]
Source: "stage\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\XRDlicious"; Filename: "{app}\XRDlicious.exe"
Name: "{autoprograms}\XRDlicious (P)RDF"; Filename: "{app}\XRDlicious.exe"; Parameters: "--prdf"

[Run]
Filename: "{app}\XRDlicious.exe"; Description: "Launch XRDlicious"; Flags: nowait postinstall skipifsilent
